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
5. Subagent shells: no network (betterleaks hook, pixi install fail). Stage work, report msg. Integrator commits. Never `--no-verify` / `SKIP=`.

## Project
- RareCollab: rare-disease variant ranking. DNA (+ optional RNA) + HPO phenotype → ranked candidate CSVs.
- Notebook-driven. README Steps 1–7 = the pipeline. Each stage writes under `work_dir`.
- Real runs = HPC only (SLURM, Apptainer/Singularity, 1× A100 80 GB, linux-64). Box can't run pipeline.
- `demo/demo_samplesheet.csv` = template, fake paths. Not runnable.

## Commands
- `just setup` → pixi dev env + prek hooks.
- `just ci` → `prek run --all-files` + `pixi run -e dev pytest -q`. Run before every commit.
- `just run` / `record` / `compare` / `profile` → HPC only.
- Python 3.14 via pixi (`pyproject.toml` `[tool.pixi.*]`). No bare pip. No conda install.
- Editable install points at the worktree that ran `pixi install`. Other worktrees: load module by path or install there.

## Code map
- `Setup.py`: refs, samplesheets, containers, LLM server (`LaunchLLMServer`, `LaunchLocalLLMServer`, `CheckLLMServer`, `LLMConfig`).
- `Features.py`: VCF → features (bcftools, gatk, VEP container).
- `DiagnosticEngine.py`: MoE scorer (torch, `MoE_finalized.pt`), candidate pick.
- `*Agent.py`: LLM judges. `Integration.py`: Copeland vote → final CSV + HTML.
- `_lib/_llm.py`: ONLY LLM HTTP path. `generate(prompt, llm_config, *, json_mode=True)`. Callers own retries.
- `_lib/*_worker.py`: ProcessPool workers. Heavy refs load once in `_init_*`.

## LLM
- llama.cpp `llama-server`, OpenAI API `/v1/chat/completions`. Ollama gone.
- Default model `unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_XL`. `llm_config` keys: `model_name, base_url, temperature, num_parallel`.
- `literature_fetch_one` wants TSV → `json_mode=False`. All other sites JSON.
- Record: `RARECOLLAB_LLM_RECORD=<dir>`. Replay: `RARECOLLAB_LLM_REPLAY=<dir>`. Never both.

## Rules
- Patient data (HPO, variants, LLM recordings, work dirs) NEVER enter repo. Tests use synthetic fixtures only.
- No output change without proof: `scripts/compare_runs.py old new` exit 0 on non-LLM files.
- pandas stays `<3.0`. VEP stays 104.3. See `docs/TODO-package-upgrades.md` before bumping anything.
- Skills (ponytail, pstack, archify) live in `.omp/skills/` (omp native path): local only, untracked (`.git/info/exclude`). Never commit. Read matching `SKILL.md` first.
- Rust only if py-spy shows one Python fn ≥ 20 % wall. Library first.
- ruff `--fix` F401 deletes re-exports used as `mod.name` and star-imported names. Check importers before accepting.
