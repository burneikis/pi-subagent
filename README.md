# pi-subagent

A simple worker subagent for pi, a cut-down version of the example `subagent` extension that ships with pi.

- One tool: `subagent({ tasks: [{ task, cwd? }, ...] })`
- Each task runs in its own `pi --mode json` child process with an isolated context and the default tools
- Model is fixed to `anthropic/claude-sonnet-5-5`, thinking level is inherited from the parent session
- Several tasks in one call run in parallel (max 8 tasks, 4 at a time)
- Live progress per worker (recent tool calls, usage), Ctrl+O shows the full markdown reports
- Ctrl+C kills the workers (SIGTERM, then SIGKILL after 5s)
- Workers get `PI_SUBAGENT_CHILD=1`, so the extension does not load inside them (no nested subagents)

## Install

```json
// ~/.pi/agent/settings.json
"packages": ["../../Code/pi-subagent"]
```

## Config

Edit the constants at the top of `index.ts`: `MODEL`, `MAX_TASKS`, `MAX_CONCURRENCY`, `WORKER_PROMPT`.

## Dev

```sh
npm install --include=dev
npm run typecheck
```
