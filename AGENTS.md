# AGENTS.md

## Sandbox (agentbox). Rules hard. No workaround.
- `/work` = box copy, persists. `/project` = user live folder, read-only. `git pull /project` to sync.
- Outside `/home/agent` gone on relaunch.
- No push. Commit in `/work`. Tell user branch.
- `git switch` blocked. Use `git worktree add -b <branch>` under `/work/.worktrees/` (in `.git/info/exclude`).
- Net: HTTPS only, exact-host allowlist. DNS/conn error = host not listed = blocker.
- No real creds. Only `$MSB_<NAME>` placeholders, work on allowed hosts only.
- Tools read-only. Pick versions in `mise.toml`. No install.
- No containers. No GPU. arm64, 6 CPU, 7 GB.
- No malware, no exploit code. Host runs endpoint security.
- Host-side fixes (user runs, applies on relaunch). Use in blocker ask:

| Need | User runs on host, then relaunch |
|---|---|
| host | `AGENTBOX_ALLOW_HOSTS="host.example" ./run.sh <project>` or add to `hosts.d/<task>.txt` |
| package registries | `AGENTBOX_EGRESS=dev ./run.sh <project>` |
| credential | `[mint]` in `launcher.toml` + `secrets.yaml` |
| tool | add to `box-mise.toml`, then `AGENTBOX_BOOTSTRAP=1 ./run.sh -- mise install` |
| push / PR | user pushes after review |

Hostnames exact. No `*`, no IP, no port. Ask narrowest.

## Blocker? Do this.
1. Hit sandbox wall (host, cred, tool, push, container). Don't retry with reworded cmd.
2. Can skip? Add blocker to `/work/.worktrees/BLOCKERS.md` (shared, git-excluded): unit, cmd, error, host-side fix from table. Move to next independent unit.
3. Can't skip (every remaining unit depends on it)? Stop. Ask user ONCE: all of `BLOCKERS.md`, each with exact host-side command.
4. End of run: `BLOCKERS.md` non-empty → list it in final report. Never fake past blocker (no stub, no mock, no skipped test pretending pass).
