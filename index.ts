/**
 * pi-subagent: a single "worker" subagent tool.
 *
 * Each task runs in its own `pi --mode json` child process (isolated context)
 * on a fixed model. Several tasks in one call run in parallel.
 */

import { spawn } from "node:child_process";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import type { Message } from "@earendil-works/pi-ai";
import {
	type ExtensionAPI,
	getMarkdownTheme,
	type JsonAgentSessionEvent,
	truncateHead,
} from "@earendil-works/pi-coding-agent";
import { Container, Markdown, Spacer, Text } from "@earendil-works/pi-tui";
import { Type } from "typebox";

const MODEL = "anthropic/claude-sonnet-5-5";
const MAX_TASKS = 8;
const MAX_CONCURRENCY = 4;
const PER_TASK_OUTPUT_CAP = 50 * 1024;
const COLLAPSED_ITEMS = 4;
const CHILD_ENV_FLAG = "PI_SUBAGENT_CHILD";

const WORKER_PROMPT = `You are a worker subagent. A parent agent delegated a task to you; you run in an isolated context window and the parent only sees your final message.

Work autonomously and finish the task using the tools available. Do not ask questions; make reasonable assumptions and state them.

End with a concise report:

## Completed
What was done (or found).

## Files Changed
- \`path/to/file\` - what changed (omit section if none)

## Notes
Anything the parent should know (assumptions, open issues). Omit if none.`;

type Status = "pending" | "running" | "done" | "failed" | "aborted";

interface Usage {
	input: number;
	output: number;
	cacheRead: number;
	cacheWrite: number;
	cost: number;
	contextTokens: number;
	turns: number;
}

interface WorkerResult {
	task: string;
	status: Status;
	messages: Message[];
	stderr: string;
	usage: Usage;
	errorMessage?: string;
}

interface Details {
	results: WorkerResult[];
}

const emptyUsage = (): Usage => ({ input: 0, output: 0, cacheRead: 0, cacheWrite: 0, cost: 0, contextTokens: 0, turns: 0 });

function finalText(messages: Message[]): string {
	for (let i = messages.length - 1; i >= 0; i--) {
		const msg = messages[i];
		if (msg.role !== "assistant") continue;
		for (const part of msg.content) if (part.type === "text" && part.text.trim()) return part.text;
	}
	return "";
}

function isActive(r: WorkerResult): boolean {
	return r.status === "pending" || r.status === "running";
}

function resultText(r: WorkerResult): string {
	if (r.status === "done") return finalText(r.messages) || "(no output)";
	const parts = [r.errorMessage, r.stderr.trim() && `stderr: ${r.stderr.trim()}`, finalText(r.messages)];
	return parts.filter(Boolean).join("\n\n") || "(no output)";
}

function capBytes(text: string, max: number): string {
	const out = truncateHead(text, { maxBytes: max, maxLines: Number.MAX_SAFE_INTEGER });
	return out.truncated ? `${out.content}\n\n[Output truncated to ${max} bytes]` : text;
}

function piInvocation(args: string[]): { command: string; args: string[] } {
	const script = process.argv[1];
	if (script && !script.startsWith("/$bunfs/") && fs.existsSync(script)) {
		return { command: process.execPath, args: [script, ...args] };
	}
	const exe = path.basename(process.execPath).toLowerCase();
	if (!/^(node|bun)(\.exe)?$/.test(exe)) return { command: process.execPath, args };
	return { command: "pi", args };
}

async function mapConcurrent<T, R>(items: T[], limit: number, fn: (item: T, i: number) => Promise<R>): Promise<R[]> {
	const results = new Array<R>(items.length);
	let next = 0;
	const workers = Array.from({ length: Math.min(limit, items.length) }, async () => {
		while (next < items.length) {
			const i = next++;
			results[i] = await fn(items[i], i);
		}
	});
	await Promise.all(workers);
	return results;
}

function runWorker(
	result: WorkerResult,
	cwd: string,
	thinking: string | undefined,
	signal: AbortSignal | undefined,
	onChange: () => void,
): Promise<void> {
	if (signal?.aborted) {
		result.status = "aborted";
		result.errorMessage = "Aborted before start";
		return Promise.resolve();
	}

	const args = ["--mode", "json", "-p", "--no-session", "--model", MODEL];
	if (thinking) args.push("--thinking", thinking);
	args.push("--append-system-prompt", WORKER_PROMPT, `Task: ${result.task}`);

	result.status = "running";
	onChange();

	return new Promise((resolve) => {
		const inv = piInvocation(args);
		let buffer = "";
		let aborted = false;
		let killTimer: NodeJS.Timeout | undefined;
		let stopReason: string | undefined;

		const handleLine = (line: string) => {
			if (!line.trim()) return;
			let event: JsonAgentSessionEvent;
			try {
				event = JSON.parse(line);
			} catch {
				return;
			}
			if (event.type !== "message_end") return;
			const msg = event.message as Message;
			if (msg.role !== "assistant" && msg.role !== "toolResult") return;
			result.messages.push(msg);
			if (msg.role === "assistant") {
				const u = result.usage;
				u.turns++;
				u.input += msg.usage.input;
				u.output += msg.usage.output;
				u.cacheRead += msg.usage.cacheRead;
				u.cacheWrite += msg.usage.cacheWrite;
				u.cost += msg.usage.cost.total;
				u.contextTokens = msg.usage.totalTokens;
				stopReason = msg.stopReason;
				if (msg.errorMessage) result.errorMessage = msg.errorMessage;
			}
			onChange();
		};

		const proc = spawn(inv.command, inv.args, {
			cwd,
			shell: false,
			stdio: ["ignore", "pipe", "pipe"],
			env: { ...process.env, [CHILD_ENV_FLAG]: "1" },
		});

		const onAbort = () => {
			if (proc.exitCode !== null || proc.signalCode !== null) return;
			aborted = true;
			proc.kill("SIGTERM");
			killTimer = setTimeout(() => proc.kill("SIGKILL"), 5000);
		};
		signal?.addEventListener("abort", onAbort, { once: true });

		proc.stdout.on("data", (data) => {
			const lines = (buffer + data.toString()).split("\n");
			buffer = lines.pop() ?? "";
			for (const line of lines) handleLine(line);
		});
		proc.stderr.on("data", (data) => {
			result.stderr += data.toString();
		});

		let settled = false;
		const finish = (code: number | null, sig: NodeJS.Signals | null, err?: Error) => {
			if (settled) return;
			settled = true;
			if (buffer.trim()) handleLine(buffer);
			if (killTimer) clearTimeout(killTimer);
			signal?.removeEventListener("abort", onAbort);

			if (aborted || stopReason === "aborted") {
				result.status = "aborted";
				result.errorMessage ||= "Aborted";
			} else if (err) {
				result.status = "failed";
				result.errorMessage = `Failed to spawn pi: ${err.message}`;
			} else if (sig || code !== 0) {
				result.status = "failed";
				result.errorMessage ||= sig ? `Killed by ${sig}` : `Exited with code ${code}`;
			} else if (stopReason === "error") {
				result.status = "failed";
			} else {
				result.status = "done";
			}
			onChange();
			resolve();
		};
		proc.on("close", (code, sig) => finish(code, sig));
		proc.on("error", (err) => finish(null, null, err));
	});
}

// ---------- rendering ----------

function fmtTokens(n: number): string {
	if (n < 1000) return `${n}`;
	if (n < 10000) return `${(n / 1000).toFixed(1)}k`;
	if (n < 1e6) return `${Math.round(n / 1000)}k`;
	return `${(n / 1e6).toFixed(1)}M`;
}

function fmtUsage(u: Usage): string {
	const parts: string[] = [];
	if (u.turns) parts.push(`${u.turns} turn${u.turns > 1 ? "s" : ""}`);
	if (u.input) parts.push(`in:${fmtTokens(u.input)}`);
	if (u.output) parts.push(`out:${fmtTokens(u.output)}`);
	if (u.cacheRead) parts.push(`R${fmtTokens(u.cacheRead)}`);
	if (u.cost) parts.push(`$${u.cost.toFixed(4)}`);
	if (u.contextTokens) parts.push(`ctx:${fmtTokens(u.contextTokens)}`);
	return parts.join(" ");
}

function shortPath(p: string): string {
	const home = os.homedir();
	return p.startsWith(home) ? `~${p.slice(home.length)}` : p;
}

function oneLine(s: string, max: number): string {
	const flat = s.replace(/\s+/g, " ").trim();
	return flat.length > max ? `${flat.slice(0, max)}...` : flat;
}

function describeToolCall(name: string, args: Record<string, any>): string {
	switch (name) {
		case "bash":
			return `$ ${oneLine(String(args.command ?? ""), 70)}`;
		case "read":
		case "write":
		case "edit":
			return `${name} ${shortPath(String(args.path ?? args.file_path ?? ""))}`;
		default:
			return `${name} ${oneLine(JSON.stringify(args), 60)}`;
	}
}

function toolCalls(messages: Message[]): string[] {
	const calls: string[] = [];
	for (const m of messages) {
		if (m.role !== "assistant") continue;
		for (const part of m.content) if (part.type === "toolCall") calls.push(describeToolCall(part.name, part.arguments));
	}
	return calls;
}

// ---------- extension ----------

const Params = Type.Object({
	tasks: Type.Array(
		Type.Object({
			task: Type.String({ description: "Self-contained task description for the worker" }),
			cwd: Type.Optional(Type.String({ description: "Working directory (default: current cwd)" })),
		}),
		{ minItems: 1, maxItems: MAX_TASKS, description: "One or more tasks. Multiple tasks run in parallel." },
	),
});

export default function (pi: ExtensionAPI) {
	// Children load the same extensions; do not let workers spawn more workers.
	if (process.env[CHILD_ENV_FLAG]) return;

	pi.on("tool_result", (event) => {
		if (event.toolName !== "subagent") return;
		const details = event.details as Details | undefined;
		if (details?.results.some((r) => r.status !== "done")) return { isError: true };
	});

	pi.registerTool({
		name: "subagent",
		label: "Subagent",
		description: [
			`Delegate tasks to worker subagents (${MODEL}), each running in its own isolated pi process with full tools (read, bash, edit, write).`,
			`Pass one task, or several independent tasks to run them in parallel (max ${MAX_TASKS}, ${MAX_CONCURRENCY} at a time).`,
			"Workers do not see this conversation: make each task self-contained (goal, relevant paths, constraints, expected output).",
			"Do not give parallel workers overlapping files to edit.",
		].join(" "),
		parameters: Params,

		async execute(_id, params, signal, onUpdate, ctx) {
			const results: WorkerResult[] = params.tasks.map((t) => ({
				task: t.task,
				status: "pending",
				messages: [],
				stderr: "",
				usage: emptyUsage(),
			}));

			const emit = () => {
				const done = results.filter((r) => !isActive(r)).length;
				onUpdate?.({
					content: [{ type: "text", text: `${done}/${results.length} workers done` }],
					details: { results: results.map((r) => ({ ...r, messages: [...r.messages] })) },
				});
			};

			await mapConcurrent(params.tasks, MAX_CONCURRENCY, (t, i) =>
				runWorker(results[i], path.resolve(ctx.cwd, t.cwd ?? "."), ctx.thinkingLevel, signal, emit),
			);

			const text =
				results.length === 1
					? capBytes(resultText(results[0]), PER_TASK_OUTPUT_CAP)
					: results
							.map((r, i) => `### Worker ${i + 1} [${r.status}]\n\n${capBytes(resultText(r), PER_TASK_OUTPUT_CAP)}`)
							.join("\n\n---\n\n");

			return { content: [{ type: "text", text }], details: { results } };
		},

		renderCall(args, theme) {
			const tasks = args.tasks ?? [];
			let text =
				theme.fg("toolTitle", theme.bold("subagent ")) +
				theme.fg("accent", tasks.length > 1 ? `${tasks.length} workers` : "worker") +
				theme.fg("muted", ` ${MODEL.split("/").pop()}`);
			for (const t of tasks) text += `\n  ${theme.fg("dim", oneLine(t.task ?? "", 80))}`;
			return new Text(text, 0, 0);
		},

		renderResult(result, { expanded }, theme) {
			const details = result.details as Details | undefined;
			if (!details?.results?.length) {
				const c = result.content[0];
				return new Text(c?.type === "text" ? c.text : "(no output)", 0, 0);
			}

			const icon = (r: WorkerResult) => {
				if (isActive(r)) return theme.fg("warning", r.status === "pending" ? "o" : "*");
				return r.status === "done" ? theme.fg("success", "✓") : theme.fg("error", "✗");
			};
			const multi = details.results.length > 1;
			const container = new Container();

			details.results.forEach((r, i) => {
				if (i > 0) container.addChild(new Spacer(1));
				const label = multi ? `worker ${i + 1}` : "worker";
				let head = `${icon(r)} ${theme.fg("accent", label)} ${theme.fg("muted", `[${r.status}]`)}`;
				if (multi) head += ` ${theme.fg("dim", oneLine(r.task, 60))}`;
				container.addChild(new Text(head, 0, 0));

				const calls = toolCalls(r.messages);
				const shown = expanded ? calls : calls.slice(-COLLAPSED_ITEMS);
				if (calls.length > shown.length)
					container.addChild(new Text(theme.fg("muted", `  ... ${calls.length - shown.length} earlier`), 0, 0));
				for (const c of shown) container.addChild(new Text(theme.fg("muted", "  > ") + theme.fg("toolOutput", c), 0, 0));

				if (r.status !== "done" && !isActive(r) && r.errorMessage)
					container.addChild(new Text(theme.fg("error", `  ${r.errorMessage}`), 0, 0));

				const out = finalText(r.messages);
				if (!isActive(r) && out) {
					if (expanded) {
						container.addChild(new Spacer(1));
						container.addChild(new Markdown(out.trim(), 0, 0, getMarkdownTheme()));
					} else {
						container.addChild(new Text(theme.fg("toolOutput", `  ${oneLine(out, 100)}`), 0, 0));
					}
				}
				const usage = fmtUsage(r.usage);
				if (usage) container.addChild(new Text(theme.fg("dim", `  ${usage}`), 0, 0));
			});

			if (!expanded && details.results.every((r) => !isActive(r)))
				container.addChild(new Text(theme.fg("muted", "(Ctrl+O to expand)"), 0, 0));
			return container;
		},
	});
}
