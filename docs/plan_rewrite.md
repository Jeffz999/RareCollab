# RareCollab modernization, llama.cpp + Inkling backend, and quick performance wins

## Context

Goals:
- Move RareCollab to Python 3.14 managed by pixi (pixi uses uv for PyPI deps).
- Add prek (ruff + betterleaks), a `justfile`, and a pinned `mise.toml`.
- Update superseded dependencies and make a few low-risk speedups.
- Replace Ollama + gpt-oss:20b with llama.cpp `llama-server` serving `unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_XL` (gpt-oss is dropped entirely).

Work environment:
- Agents work in the `/work` sandbox: no container runtime, no GPU, 6 CPU / 7 GB, arm64, HTTPS allowlist.
- All units land on the git branch `modernize`, built in worktrees.

The work is done when:
- `just ci` passes on the box.
- The user can check out two copies on the HPC (1× A100 80 GB, SLURM + Singularity, linux-64), the original `main` and `modernize`. The user runs both on the same samples, compares them with `scripts/compare_runs.py`, and pushes manually.

Rust: recommendation only, gated on a profile (Step 10).

## Findings that drive decisions

- **Superseded or blocked dependencies.** Checked 2026-12-01 against PyPI metadata, PyPI README text grepped for deprecat|supersed|unmaintained|archived|renamed|successor, GitHub `archived` flags, and web search:

  | Dep | Pinned now | Status | Decision |
  |---|---|---|---|
  | `pyranges>=0.1,<1.0` | 0.1.7 | **README "Deprecation note!": "Version 1 will soon replace version 0… encourage existing v0 users to migrate"** (repo renamed `pyranges/pyranges0`). It also blocks 3.14: dependency `ncls` 0.0.71 has wheels only up to cp312 | Migrate the single use (`DiagnosticEngine.py:7,418-432`) to `pyranges1`. Pin `pyranges1>=1.3.4,<1.5`: 1.5.1 requires `gtfreader>=0.3.1`, which has no wheels (sdist build would need a Rust toolchain); 1.3.4 resolves with abi3 `ruranges` wheels on both platforms |
  | `pandas>=2.0,<3.0` | 2.3.3 | 3.1.2 exists | **Keep `<3.0`.** pandas 3 changes default string dtype and copy-on-write semantics across all code. 2.3.3 has cp314 wheels |
  | `torch>=2.0` | — | 2.15.0. Torch's only use is the MoE variant scorer: `DiagnosticEngine.MoE` :164, a per-domain MLP mixture-of-experts, inference only, loading `ref_dir/rarecollab/MoE_finalized.pt` (`Setup.py:271`). The PyPI wheel pulls ~3 GB of `nvidia-*` CUDA 13 packages | Keep the PyPI CUDA `torch` on linux-64, so H2 matches `main` exactly; `main` uses fp16 autocast on CUDA (:275). Override with conda `pytorch-cpu` on linux-aarch64 (box) |
  | `phrank>=1.6` | 1.6 | sdist only, no release since 2018, no project URL. `phrank-py` 0.2.18 (Rust bindings, 2026) is **not** a successor: different API (cohort pairwise matrix via Phenopackets), no cp314 wheels, no aarch64 wheels | Keep `phrank`; uv builds it from sdist |
  | `pysam`, `pyreadr`, `biopython`, `scipy`, `numpy`, `pyarrow`, `pronto`, `requests`, `tqdm` | — | All have cp314 wheels or are pure Python | Keep; raise floors to resolved versions (Step 1) |
  | conda `bcftools` | — | Unpinned, linux-64 resolves to **1.5 (2017)** | Pin `bcftools >=1.22` (resolves 1.24). `htslib`/`samtools` resolve 1.24/1.25 |
  | conda `gatk4` | — | 4.6.2.0 noarch; solves beside python 3.14 | Keep |
  | `bioconductor-fraser` | `fraser_install` message says `=2.2.0` | 2.6.1 solves with r-base 4.5.3 | Pin `>=2.2` (`MIN_FRASER = "1.99.0"` in `Setup.py:305` still holds) |
  | `ollama/ollama:0.18.0` container | — | Replaced | `ghcr.io/ggml-org/llama.cpp` server-cuda; latest release `b12900` (2026-12-01) |
  | SingularityCE | `CheckRequiredTools` suggests `conda install singularityce` (`Setup.py:316`) | **End of life:** "SingularityCE 4.6.0 is expected to be the final release… security, bugfix, and feature development will no longer be performed" (sylabs/singularity README; repo archived 2026-10-26). Successor is Apptainer (v1.6.0, conda-forge `apptainer` 1.5.5) | Step 8b: resolve the container binary as `apptainer` first, then `singularity`, everywhere; change the install hint to `conda install -y -c conda-forge apptainer` |
  | VEP container `ensemblorg/ensembl-vep:release_104.3` (`Setup.py:87`) | — | Latest is `release/116.3`, but the VEP cache in the reference bundle is versioned to the release (unverified — confirm first by listing `references.vep.cache_dir`), and newer VEP changes annotations feeding the MoE model | **Keep 104.3.** Upgrading needs a new reference bundle and a retrained or revalidated MoE; out of scope |
  | `Bio.Entrez` | — | Biopython `DEPRECATED.rst`: `Entrez.egquery` removed in 1.87 | Not used (`grep -rn egquery src` returns nothing); no change |
  | requests, tqdm, pysam, pronto, pyreadr, numpy, scipy, pyarrow, torch, llama.cpp, gatk, bcftools, FRASER, OUTRIDER | — | No deprecation text; GitHub repos active (`archived=false`, pushed Oct–Dec 2026) | No change beyond the floors in Step 1 |

- **Tool versions:** the box's installed tools are pixi 0.84.2, uv 0.13.9, prek 0.5.11, just 1.59.0, betterleaks 1.10.1, node 24.22.3. Upstream releases are newer: pixi 0.85.0, uv 0.13.10, prek 0.6.0. Box tools are read-only, so `mise.toml` pins the installed versions.
- **pixi probe:** a pixi probe (`/tmp/pxprobe`) solved `python 3.14.10` + `pysam 0.24.1` + `pytorch-cpu 2.15.0` + `bcftools 1.24` + `gatk4 4.6.2.0` + `bioconductor-fraser 2.6.1` + `py-spy 0.4.4` for linux-64 and linux-aarch64 with channels `conda-forge, bioconda`.
- **pixi pyproject support** (docs `docs/python/pyproject_toml.md`):
  - `requires-python` becomes the pixi `python` dependency.
  - `[project].dependencies` become pypi-dependencies, and a same-name `[tool.pixi.dependencies]` conda entry overrides them.
  - `[dependency-groups]` become pixi features of the same name.
  - Environments are declared in `[tool.pixi.environments]` with `solve-group`.
  - The editable self-install is `[tool.pixi.pypi-dependencies] rarecollab = { path = ".", editable = true }`.
- **LLM call sites:** 7 sites all post `{"model","prompt","stream":False,"options":{"temperature"}}` to `/api/generate` and read only `"response"`.
  - 6 sites parse JSON: `DatabaseAgent.call_ollama_one` :200, `InSilicoAgent.insilico_llm_one` :142, `PhenotypeAgent.hpo_llm_one` :344, `omim_llm_one` :620, `literature_llm_one` :1139, `RNAAgent._rna_llm_one` :731.
  - **`PhenotypeAgent.literature_fetch_one` :1024 parses TSV** (`pd.read_csv(StringIO(...), sep="\t")` :1089).
  - Retry loops exist in the 4 Phenotype sites and the RNA site. Database and InSilico do not retry and raise on bad JSON.
- **GGUF:** `unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_XL.gguf` is 17.6 GB. The model is a 26.2B MoE, 3.4B active, with 12 middle layers looped 3×, so it is slower per token than its active count suggests. Unsloth's card says minimum reasoning effort "does not fully disable reasoning". `mmproj-*` files are vision-only and not needed.
- **`demo/demo_samplesheet.csv`** is a template with `/path/...` placeholders. The HPC runs use the user's own samplesheet.

## Execution order

```mermaid
flowchart LR
  S0[0 worktrees + skills] --> S1[1 tooling + deps] --> S2[2 format commit]
  S2 --> S3[3 pyranges1]
  S2 --> S4[4 LLM client] --> S8[8 llama.cpp + Inkling]
  S2 --> S5[5 harness]
  S2 --> S6[6 HPO_SIM hoist]
  S2 --> S7[7 vectorize + bcftools pipe]
  S2 --> S8b[8b apptainer]
  S3 & S5 & S6 & S7 & S8 & S8b --> H[HPC: H1-H4] --> S10[10 Rust decision]
```

- Steps 3, 4, 5, 6 and 7 are independent. Run them as parallel subagents, one worktree each, after Step 2 lands.
- Step 8 depends on Step 4.
- Each subagent gets its step text verbatim plus the gate. Subagents do not run builds or tests mid-flight.
- The integrating agent re-runs each gate before merging.
- Blocker policy (also in `AGENTS.md`). On a sandbox wall, log it to `/work/.worktrees/BLOCKERS.md` and continue with any unit that does not depend on it. Stop and ask the user once, listing every blocker, only when no runnable unit remains. Known dependents: Step 1 needs PyPI/conda (checked reachable today). Step 8 needs `ghcr.io`/GitHub API for the tag check. Every other step can proceed without the network once Step 1 has installed.

## Approach

### Step 0 — Worktrees, `AGENTS.md` (sandbox rules), vendored skills

- Never modify the `/work` checkout. It stays on `main`, and `git switch` is blocked by policy; `git worktree add -b` works.
- Append `.worktrees/` to `/work/.git/info/exclude`. This keeps the user's uncommitted `.gitignore` untouched.
- `git -C /work worktree add /work/.worktrees/modernize -b modernize main`.
- Per unit:
  1. `git -C /work worktree add /work/.worktrees/<unit> -b modernize-<unit> modernize`.
  2. Land it from `/work/.worktrees/modernize` with `git merge --no-ff modernize-<unit>`.
  3. Then `git worktree remove /work/.worktrees/<unit>`.
  - If merge is refused, use `git cherry-pick`. If that is also refused, leave the branches and list them in the final report.
- First commit on `modernize`, before anything else: create `/work/.worktrees/modernize/AGENTS.md` with the content below and commit it as `Add AGENTS.md (sandbox rules)`. No `AGENTS.md` exists today. Every subagent reads it first.

  ````markdown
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
  ````

- Commit `cp -r /work/.agents /work/.worktrees/modernize/` as `Vendor ponytail, pstack (prompt-only) and archify skills`.
- Do not carry `/work/docs/`, `/work/archify/` or `/work/resources/`.

### Step 1 — Tooling and dependency floors (unit `tooling`)

`pyproject.toml` (keep `[build-system]` setuptools and the package-data tables). The `[project]` table becomes:

```toml
requires-python = ">=3.14"
dependencies = [
    "requests>=2.34",
    "pandas>=2.3.3,<3.0",
    "tqdm>=4.70",
    "numpy>=2.5",
    "pyranges1>=1.3.4,<1.5",
    "torch>=2.15",
    "pysam>=0.24.1",
    "pronto>=2.7.4",
    "biopython>=1.88",
    "scipy>=1.18",
    "pyreadr>=0.5.9",
    "phrank>=1.6",
    "pyarrow>=26",
]

[dependency-groups]
dev = ["pytest>=9.2", "hypothesis>=6.170", "ruff>=0.17.6"]
```

Pixi tables, appended to `pyproject.toml`:

```toml
[tool.pixi.workspace]
channels = ["conda-forge", "bioconda"]
platforms = ["linux-64", "linux-aarch64"]

[tool.pixi.pypi-dependencies]
rarecollab = { path = ".", editable = true }

[tool.pixi.target.linux-aarch64.dependencies]
pytorch-cpu = ">=2.15"

[tool.pixi.feature.hpc]
platforms = ["linux-64"]

[tool.pixi.feature.hpc.dependencies]
samtools = ">=1.22"
bcftools = ">=1.22"
htslib = ">=1.22"
gatk4 = ">=4.6"
wget = "*"
gzip = "*"
file = "*"
bioconductor-fraser = ">=2.2"
py-spy = ">=0.4"

[tool.pixi.environments]
default = { features = [], solve-group = "default" }
dev = { features = ["dev"], solve-group = "default" }
hpc = { features = ["hpc", "dev"], solve-group = "hpc" }

[tool.ruff]
target-version = "py314"
line-length = 100
extend-exclude = [".agents", "archify", "resources"]

[tool.ruff.lint]
select = ["E4", "E7", "E9", "F", "I", "UP"]
```

- `singularity` is deliberately absent; the HPC supplies it via `module load`.
- If `pixi lock` reports that the aarch64 `pytorch-cpu` conda package conflicts with the PyPI `torch` requirement, which can happen if pixi's conda→PyPI name mapping does not treat it as `torch`, do this instead:
  - remove the target table;
  - make torch platform-conditional: `"torch>=2.15; platform_machine == 'x86_64'"`;
  - add `[tool.pixi.target.linux-aarch64.dependencies] pytorch-cpu = ">=2.15"`.

`Setup.py:319`: change `fraser_install` to `"conda install -y -c conda-forge -c bioconda 'bioconductor-fraser>=2.2'"` (matches the pin).

New `.pre-commit-config.yaml`:
- Hygiene hooks `trailing-whitespace`, `end-of-file-fixer`, `check-merge-conflict`, `check-added-large-files` (`args: [--maxkb=2048]`), with `exclude: ^(\.agents|archify)/`.
  - Source: `repo: builtin` if `prek --help` or `prek run --help` documents builtin hooks (unverified — confirm first). Otherwise `repo: https://github.com/pre-commit/pre-commit-hooks`, `rev:` the latest tag from `gh release list -R pre-commit/pre-commit-hooks -L 1`.
- `repo: local` hooks, all `language: system`:
  - `ruff-check`: `entry: pixi run -e dev ruff check --fix`, `types: [python]`.
  - `ruff-format`: `entry: pixi run -e dev ruff format`, `types: [python]`.
  - `betterleaks`: `entry` is the staged-diff scan from `betterleaks --help`. It is a gitleaks fork, so expect `betterleaks git --staged --redact` (unverified — confirm first). `pass_filenames: false`.

New `justfile`. All HPC recipes run from the repo root of the copy being exercised:

```just
setup:
    pixi install -e dev
    prek install
lint:
    prek run --all-files
test:
    pixi run -e dev pytest -q
ci: lint test
run samplesheet ref_dir work_dir llm_url:
    pixi run -e hpc python scripts/run_demo.py --samplesheet {{samplesheet}} --ref-dir {{ref_dir}} --work-dir {{work_dir}} --llm-url {{llm_url}}
record samplesheet ref_dir work_dir llm_url:
    RARECOLLAB_LLM_RECORD={{work_dir}}/llm-recordings just run {{samplesheet}} {{ref_dir}} {{work_dir}} {{llm_url}}
compare a b:
    pixi run python scripts/compare_runs.py {{a}} {{b}}
profile samplesheet ref_dir work_dir llm_url:
    pixi run -e hpc py-spy record --subprocesses -o {{work_dir}}/profile.svg -- python scripts/run_demo.py --samplesheet {{samplesheet}} --ref-dir {{ref_dir}} --work-dir {{work_dir}} --llm-url {{llm_url}}
```

New `mise.toml`:

```toml
[tools]
uv = "0.13.9"
pixi = "0.84.2"
prek = "0.5.11"
just = "1.59.0"
betterleaks = "1.10.1"
node = "24.22.3"
```

New `tests/conftest.py` (empty). Until Step 4 lands, `pytest` exits 5 (no tests), so this step's gate uses `just lint` only.

Gate (in `/work/.worktrees/tooling`):
- `pixi lock` succeeds.
- `pixi install -e dev` succeeds.
- `pixi run -e dev python -c "import RareCollab, pysam, pyreadr, phrank, torch, pronto, Bio, pyarrow; print('ok')"` prints `ok`.
- `pixi run -e dev python -c "import sys; assert sys.version_info[:2] == (3, 14)"` succeeds.

Before Step 3, `import RareCollab` fails on `import pyranges`. So for this gate only, the first import list omits `RareCollab` and instead runs `pixi run -e dev python -c "import pyranges1"`.

If any package fails to install on 3.14:
1. Move it to `[tool.pixi.dependencies]` (its conda-forge/bioconda name) and retry.
2. If it still fails, change every `3.14`/`py314` in this step to `3.13`/`py313`, and name the package in the commit message.

### Step 2 — One-time mechanical format commit (on `modernize`)

1. Run `pixi run -e dev ruff check --fix src scripts tests`, then `pixi run -e dev ruff format src scripts tests`.
2. Fix remaining `F` findings by hand. If an `F821` is not an obvious typo, add `# noqa: F821` and list it in the commit message.
3. Commit as `Apply ruff format and safe autofixes (mechanical)`.
4. Add `.git-blame-ignore-revs` containing that full SHA and commit it separately.

Gate: `prek run --all-files` passes, and `pixi run -e dev python -m compileall -q src` exits 0.

### Step 3 — Migrate pyranges → pyranges1 (unit `pyranges1`)

- `DiagnosticEngine.py:7` becomes `import pyranges1 as pr`.
- `:424-427`: keep the two `pr.PyRanges(...)` constructions and replace `gr_pt.join(gr_iv).df` with the pyranges1 overlap join. In pyranges1 1.3 this is `gr_pt.join_overlaps(gr_iv)`, which returns a DataFrame subclass, so `.df` goes away. Its overlapping-column suffix defaults to `"_b"`, which keeps `Start_b`/`End_b` for the rename at :431. (unverified — confirm both names in the installed package with `pixi run -e dev python -c "import pyranges1, inspect; print(inspect.signature(pyranges1.PyRanges.join_overlaps))"`.)
- Wrap the result in `pd.DataFrame(...)` before the `groupby` at :428, so downstream code sees a plain DataFrame.
- The `strand` column dropped at :432 must still exist after the join. If pyranges1 treats lowercase `strand` as a strand column and drops or renames it, change the drop list to `errors="ignore"` for `strand` only.

Test `tests/test_pyranges_join.py`:
- Fixture: 3 points on `chr1` at 100, 200, 300 (End = Start + 1), and 3 intervals `[90,110)`, `[150,250)`, `[400,500)`, each with `Fraser_pvaluesBetaBinomial_jaccard` 0.01/0.02/0.03 plus `strand`, `hgnc_symbol`, `geneSymbol` columns.
- Check that the new code yields `varId`s {point1, point2} with `Fraser_junction_start` 90 and 150 and p-values 0.01 and 0.02.
- The expected values are hard-coded. They were derived by hand from half-open overlap semantics, the same semantics `pyranges` 0.1 uses.
- Extract :418-432 into a module-private `_fraser_variant_hits(data: pd.DataFrame, splicing_data: pd.DataFrame) -> pd.DataFrame` so the test can call it. The `MoE` body calls it in place of those lines.

### Step 4 — Shared LLM client with record/replay (unit `llm-client`, Ollama wire format kept)

New `src/RareCollab/_lib/_llm.py`. No equivalent exists; the 7 sites copy-paste `requests.post`.

```python
_SESSION = requests.Session()
_LOCK = threading.Lock()
_REPLAY_COUNTS: dict[str, int] = {}

def generate(prompt: str, llm_config: dict, *, json_mode: bool = True, timeout: int = 600) -> str:
    """One completion; returns text stripped. One HTTP call, no retries (callers own retries)."""

def _reset_replay() -> None: ...
```

- **Wire format (this step):** `POST {llm_config["ollama_url"].rstrip("/")}/api/generate` with body `{"model": llm_config["model_name"], "prompt": prompt, "stream": False, "options": {"temperature": float(llm_config["temperature"])}}`. `json_mode` is accepted but unused until Step 8. Then `raise_for_status()` and return `r.json().get("response", "").strip()`.
- **Env vars**, read on each call:
  - Both `RARECOLLAB_LLM_RECORD` and `RARECOLLAB_LLM_REPLAY` set → raise `RuntimeError("Set only one of RARECOLLAB_LLM_RECORD and RARECOLLAB_LLM_REPLAY")`.
  - Key: `hashlib.sha256(json.dumps({"model": model_name, "prompt": prompt, "temperature": float(temperature), "json_mode": json_mode}, sort_keys=True).encode()).hexdigest()`.
  - Record: after success, append `{"model","prompt","temperature","json_mode","response"}` as one JSON line to `<dir>/<key>.jsonl`, under `_LOCK`. Create the dir with `mkdir(parents=True, exist_ok=True)`.
  - Replay: no HTTP. Under `_LOCK`, set `n = _REPLAY_COUNTS.get(key, 0)`, then increment it, and return line `n`'s `"response"`. Missing file or line → `RuntimeError(f"No LLM recording for key {key} (call #{n}) in {dir}")`.
- **Callers:** replace each `requests.post` + `raise_for_status` + `.get("response","").strip()` with `generate(prompt_text, llm_config)`. For `literature_fetch_one`, use `generate(prompt_text, llm_config, json_mode=False)`. Keep every retry loop and parser unchanged.
- Signatures change from `(model_name, ollama_url, temperature, ...)` to `(llm_config, ...)`. Update the matching `ex.submit` in the same file:
  - `DatabaseAgent.call_ollama_one` → rename to `llm_one` (submit :464-469).
  - `InSilicoAgent.insilico_llm_one` (:335-341).
  - `PhenotypeAgent.hpo_llm_one` (:474-480).
  - `omim_llm_one` (:755-761).
  - `literature_fetch_one` (:1321-1327).
  - `literature_llm_one` (:1358-1364).
- `RNAAgent._rna_llm_one` already takes `llm_config`; replace :737-749 only.
- Remove a file's `import requests` only if nothing else in it uses `requests`. `DatabaseAgent.Call_NCBI_API` and the PubMed efetch still do.
- Gate grep: `grep -rn "api/generate" src` returns only `_lib/_llm.py`.

`tests/test_llm.py` (monkeypatch `_llm._SESSION.post`, `tmp_path`, `_reset_replay()` in an autouse fixture):
1. Record writes one `.jsonl` line with all 5 fields.
2. Replay returns `"a"`, `"b"`, `"c"` for 3 identical calls after recording 3 different responses, and never calls `post` (the patched `post` raises).
3. Replay with an unknown key raises, with a message containing `No LLM recording for key`.
4. Both env vars set raises.
5. `json_mode=False` and `json_mode=True` produce different keys.

### Step 5 — Two-copy comparison harness (unit `harness`)

**New `scripts/run_demo.py` (argparse).** It runs the README DNA-only path and must also run unchanged on the original `main` checkout. Copy it there by hand; it uses only public functions that exist on `main`, and it detects the config key (see below).

Args:
- Required: `--samplesheet`, `--ref-dir`, `--work-dir`, `--llm-url`.
- `--out-dir`, default `<work-dir>/integrated`.
- `--ref-ver`, default `hg38`.
- `--model`, default `None` → `Setup.LLMConfig`'s default for that checkout.
- `--num-parallel`, default 2.
- `--temperature`, default 0.7.
- Env `NCBI_EMAIL` and `NCBI_API_KEY`; each is optional, and unset means `None`.

Sequence, with kwargs copied from each README block:
1. `Setup.ResolveReferenceInputs`, `Setup.BuildReferenceIndex`, `Setup.PrepareSingularityImages`, `Setup.LoadSamplesheet`, `Setup.RecommendWorkerConfig`.
2. `Features.ProcessVCF`, `Features.GenerateFeatures`.
3. `DiagnosticEngine.MoE`, `DiagnosticEngine.Candidates`.
4. `Setup.CheckLLMServer(url, model)`.
5. `Setup.LLMConfig(...)`, passing the URL under whichever keyword `inspect.signature(Setup.LLMConfig).parameters` contains, `base_url` or `ollama_url`.
6. `DatabaseAgent.RunAgent`, `InSilicoAgent.RunAgent`, `PhenotypeAgent.Preprocessing`, `PhenotypeAgent.RunAgent_HPO`, `PhenotypeAgent.RunAgent_OMIM`, `PhenotypeAgent.RunAgent_Literature`.
7. `Integration.Review`.

Timing: time each call with `time.perf_counter()` and write `<work-dir>/timings.json` as `{"<Module>.<Function>": seconds, ..., "total": seconds}`. No RNA and no Trio steps.

**New `scripts/compare_runs.py A B`.** Walk both trees and compare files present in both:
- `.feather`/`.parquet` → `pd.testing.assert_frame_equal(check_exact=False, rtol=1e-9)`.
- `.json` → parsed equality.
- `.vcf.gz` → decompressed lines, ignoring header lines starting `##fileDate`, `##bcftools_`, `##GATKCommandLine`, `##source`.
- `.csv`/`.tsv`/`.txt` or no extension (`-cz`, `-dx`) → `pd.read_csv(sep=None, engine="python")` equality when parseable, else bytes.

Skip `timings.json`, `llm-recordings/`, `*.tbi`, `*.csi`, `*.log`, `*.sif`, `profile.svg`.

Classify each path:
- **LLM-derived:** any path under `AgentEvaluation/` or `Agents/`, and the integrated output dir. Mismatches print `LLM_DIFF <path>` and do not fail. The model differs between copies, so these are expected to differ.
- **Everything else:** mismatches print `DIFF <path>: <first difference>` and set exit 1.
- Files present in one tree only print `ONLY_IN_A`/`ONLY_IN_B`. Exit 1 only if the path is not LLM-derived.

Finally, print a two-column timings table from both `timings.json` files with a ratio column B/A.

`tests/test_compare_runs.py` (`tmp_path` trees), expected exit codes:

| Case | Expected exit |
|---|---|
| one-cell `.feather` diff outside `Agents/` | 1, output names the file |
| identical trees | 0 |
| VCFs differing only in `##fileDate` | 0 |
| differing `Agents/x.json` | 0, prints `LLM_DIFF` |
| extra non-LLM file in B | 1 |

### Step 6 — Hoist per-sample reference loading in HPO_SIM (unit `hpo-sim-hoist`)

`_lib/_hpo_sim_worker.HPO_SIM` (:180) re-reads and re-groups patient-independent tables for every sample:
- `omim_hgmd_phen` (:218-232)
- `omim_pheno` (:247-264, `HPO_term` :273-280)
- `omim_genemap2` via `pyreadr` (:283-288)

Changes:
1. Add `prepare_hpo_sim_tables(references, hpo_ontology) -> dict` in the same file. It returns:
   - `"hgmd_grouped"`: :224-232 result, or `None` when `len(hgmd_df) == 0`.
   - `"omim_grouped"`: :254-264 result plus `HPO_term` from :280.
   - `"genemap2_uniq"`: :286-288.
2. Build the groups with `.agg(" ".join)` on a column pre-cast via `astype(str)`, replacing `.apply(lambda s: " ".join(s.astype(str)))`. Keep `dropna=False` and the default sort.
3. `_init_worker` (:37) stores it as `_WORKER_RESOURCES["hpo_sim_tables"] = prepare_hpo_sim_tables(references, hpo_resources["hpo_ontology"])`. Build `hpo_resources` first in a local variable.
4. `HPO_SIM` gains a parameter `hpo_sim_tables: dict` after `hpo_resources`. `_hpo_sim_worker_run` (:46) passes it. `HPO_SIM` has no other caller (`grep -rn "HPO_SIM(" src` → only :49).
5. Inside `HPO_SIM`, `.copy()` each table before mutating. If `hgmd_grouped is None`, write the empty-columns file as :221-222 does.

Test `tests/test_hpo_sim_hoist.py`:
- Synthetic `SimpleNamespace(omim=SimpleNamespace(omim_obo, omim_hgmd_phen, omim_pheno, omim_genemap2))` under `tmp_path`:
  - 6-term `.obo`;
  - 3-row HGMD and OMIM TSVs;
  - 2-row genemap2 written with `pyreadr.write_rds`.
- Load the old module from `git show main:src/RareCollab/_lib/_hpo_sim_worker.py` into `tmp_path` and import it via `importlib.util`.
- Assert the old and new `-cz`/`-dx` outputs are byte-identical.
- Second case: an empty HGMD table → empty `-cz` with the 6 header columns.

### Step 7 — Vectorize two per-variant string sweeps; pipe one bcftools step (unit `vectorize`)

These are the only per-variant `.apply` sweeps that have a direct `.str` equivalent. The other `iterrows` loops are left alone: `scoring.py:36,64` and `annotation_pipeline.py:330` use helpers that mutate the row Series (they are Step 10 candidates); `Integration.py`, `Setup.py:719` and `_rna_worker.py:855` loop over tens of rows.

- `_lib/_join_phrank_worker.py:253-254` becomes `merged["varId"] = merged["varId"].str.split("_E", n=1).str[0].str.split("_-", n=1).str[0]`.
- `_lib/_merge_worker.py:564-566` becomes:

  ```python
  hr = patient["hgmd_rs"]
  is_str = hr.map(type).eq(str)
  patient["hgmd_rs"] = hr.where(~is_str, hr.str.split(",", n=1).str[0]).where(is_str, hr.astype(str))
  ```

- `Features.CONVERT_GVCF`: replace :186-187 with a pipe and delete `step1_1` (:178):

  ```python
  view = subprocess.Popen(["bcftools", "view", "-r", standard_chrs, str(step1), "-Ou"], stdout=subprocess.PIPE)
  subprocess.run(["bcftools", "sort", "-", "-Oz", "-o", str(step2)], stdin=view.stdout, check=True)
  view.stdout.close()
  if view.wait():
      raise subprocess.CalledProcessError(view.returncode, view.args)
  ```

  `step1` stays bgzipped and indexed (:183-184) because `-r` requires an index.

`tests/test_vectorize.py` (hypothesis): compare the old lambda and the new expression with `pd.testing.assert_series_equal`.
- `varId` from `st.lists(st.text(alphabet="ACGT_E-:0123456789", max_size=30))`.
- `hgmd_rs` from `st.lists(st.one_of(st.text(alphabet="rs0123456789,-"), st.floats(allow_nan=True), st.integers()))`, wrapped in an `object`-dtype Series.

The bcftools pipe is checked on the HPC (H2: non-LLM `DIFF` = none).

### Step 8 — Cut over to llama.cpp serving Inkling-2-Mini (unit `llamacpp`, after Step 4)

**`_lib/_llm.generate`** sends `POST {llm_config["base_url"].rstrip("/")}/v1/chat/completions` with body:

```python
{"model": llm_config["model_name"],
 "messages": [{"role": "user", "content": prompt}],
 "temperature": float(llm_config["temperature"]),
 "stream": False,
 **({"response_format": {"type": "json_object"}} if json_mode else {})}
```

- It returns `(r.json()["choices"][0]["message"]["content"] or "").strip()`. `response_format` grammar-constrains output to valid JSON, so the non-retrying Database/InSilico sites stop failing on prose or code-fenced answers.
- If the response text starts with `<think>`, strip through the first `</think>` before returning. This is a guard for the template not separating reasoning.
- Add test 6 to `tests/test_llm.py`: stub `post` and assert the exact body for both `json_mode` values.

**Rename `ollama_url` → `base_url`.** It is a clean break with no alias.
- `Setup.LLMConfig(model_name="unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_XL", base_url="http://127.0.0.1:12321", num_parallel=1, temperature=0.7)` returns `{"model_name","base_url","temperature","num_parallel"}`.
- Update the docstrings at `DatabaseAgent.py:302`, `InSilicoAgent.py:230`, `PhenotypeAgent.py:437,718,1258`, `RNAAgent.py:997`.
- Gate: `grep -rni ollama src README.md` returns nothing.

**`Setup.py:1127`** becomes `LLAMACPP_CONTAINER = "docker://ghcr.io/ggml-org/llama.cpp:server-cuda-b12900"`.
- `b12900` is the latest release on 2026-12-01; the tag naming `server-cuda-b<N>` is unverified — confirm first with `gh api /orgs/ggml-org/packages/container/llama.cpp/versions --jq '.[0].metadata.container.tags'`.
- If the API is unauthorized, use `server-cuda` and write the resolved digest into the commit message.
- The image entrypoint path `/app/llama-server` is unverified — confirm first from the repo's `.devops/cuda.Dockerfile` via `gh api repos/ggml-org/llama.cpp/contents/.devops/cuda.Dockerfile -H "Accept: application/vnd.github.raw"`.

**New `_llama_server_args(binary: str, model_name: str, host: str, port: int, num_parallel: int, ctx_per_slot: int) -> list[str]`**, module-private in `Setup.py`, returns:

```python
[binary, "-hf", model_name, "--alias", model_name, "--host", host, "--port", str(port),
 "--parallel", str(num_parallel), "--ctx-size", str(ctx_per_slot * num_parallel),
 "-ngl", "999", "--jinja"]
```

`--jinja` applies the GGUF's chat template so reasoning goes to `reasoning_content`, not `content`. If H3 shows reasoning text in answers, add `"--reasoning-format", "deepseek"` here.

**`CheckLLMServer(base_url, model_name=None, timeout=5)`:**
1. `GET {url}/health`. On a non-200 status or `RequestException`, raise `RuntimeError(f"No llama.cpp server answering at {url} ({detail}). Start one with Setup.LaunchLocalLLMServer() on this machine, or Setup.LaunchLLMServer() on SLURM, or pass the URL of a server running elsewhere.")`.
2. `GET {url}/v1/models` and set `models = [m["id"] for m in resp.json()["data"]]`.
3. If `model_name` is given and not in `models`, raise `RuntimeError(f"{url} is running but serves {models}, not {model_name!r}. Relaunch it with model_name={model_name!r}.")`.
4. Print `LLM server ready: {url}; model={model_name}; {len(models)} model(s) available` and return `models`.

**`LaunchLLMServer`** (:1199):
- Defaults: `model_name="unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_XL"`, `job_name="llm_server"`, `timeout_seconds=1800` (the server downloads the 17.6 GB GGUF at first start into `$LLAMA_CACHE`, default `~/.cache/llama.cpp`, which Singularity binds via `$HOME`). Add `ctx_per_slot=32768`.
- The sbatch body (:1264-1276) becomes `{singularity_bin} exec --nv {LLAMACPP_CONTAINER} {shlex.join(_llama_server_args("/app/llama-server", model_name, "0.0.0.0", port, num_parallel, ctx_per_slot))}`.
- The readiness loop (:1338-1353) polls `GET /health` every 3 s until it returns 200, then calls `CheckLLMServer(base_url, model_name)`.
- Return `{"model_name","base_url","num_parallel","job_id","node","mem","gpus"}`.

**`LaunchLocalLLMServer`** (:1363):
- Same new defaults plus `ctx_per_slot=32768`; the log file is `llama-server.log`.
- Reuse check: `GET /health` == 200.
- Container path: `[exe, "exec", *nv, container, *_llama_server_args("/app/llama-server", ...)]`.
- Host path: `_llama_server_args("llama-server", ...)`. It requires `shutil.which("llama-server")`, else raises `RuntimeError(f"llama-server is not on PATH and nothing answers at {url}. Serve it from the image with container=Setup.LLAMACPP_CONTAINER, or pass base_url to Setup.LLMConfig if a server runs somewhere else.")`.
- Delete the pull logic (:1470-1480). Finish with `CheckLLMServer(url, model_name)`.
- Return `{"model_name","base_url","num_parallel","pid","node","reused"}`.

**Other `Setup.py` changes:**
- `PrepareSingularityImages(ref_dir, include_llm=True)` (:64) sets `images["llm"] = (LLAMACPP_CONTAINER, "llama-cpp-server.sif")`, and returns `SingularityImages(vep=results["vep"], llm=results.get("llm"))` (:134).
- `_lib/_references.py:14-16`: rename the `SingularityImages` field `ollama: Path | None = None` to `llm: Path | None = None`. README :584/:591/:609 `singularity_images.ollama` become `singularity_images.llm`.
- In `StopLLMServer` (:1486), replace Ollama wording only.

README Step 1.3, Step 4.1 and the intro line change to the new names and defaults.

`tests/test_llamacpp.py`:
- `_llama_server_args("/app/llama-server", "unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_XL", "0.0.0.0", 12321, 2, 32768)` equals the literal list, with `"--ctx-size", "65536"`.
- Run a stdlib `http.server` stub on an ephemeral port that serves `/health` → 200, `/v1/models` → `{"data":[{"id":"m"}]}`, and `/v1/chat/completions` → `{"choices":[{"message":{"content":" {\"a\":1} "}}]}`. Against it:
  - `CheckLLMServer(url, "m")` returns `["m"]`.
  - `CheckLLMServer(url, "x")` raises with a message containing `serves ['m']`.
  - With the stub stopped, the error message contains `No llama.cpp server`.
  - `generate("p", {"base_url": url, "model_name": "m", "temperature": 0.7})` returns `{"a":1}`.
  - Stub content `"<think>x</think>{\"a\":1}"` returns `{"a":1}`.

### Step 8b — Apptainer-first container binary (unit `apptainer`, independent)

SingularityCE is end-of-life: its repo was archived 2026-10-26, and 4.6.0 is its final release. Apptainer is the maintained successor and keeps the same `exec`/`pull` CLI. Today there are three resolution paths, and only one of them already knows about apptainer:
- `_container_exec` (`Setup.py:1179`) tries `("singularity", "apptainer")`.
- `LaunchLLMServer` (:1238) uses `shutil.which("singularity", path=search)` only.
- `Features.ANNOTATE_BY_VEP` (`Features.py:1040`) hardcodes `"singularity"`.

Changes:
- `_container_exec`: change the search order to `("apptainer", "singularity")`. Update the docstring to say it resolves the container binary.
- `LaunchLLMServer` :1238-1242: replace with `singularity_bin = _container_exec()`.
  - `_container_exec` already searches `_login_env("singularity")`'s PATH. Change that call to `_login_env("apptainer", "singularity")` so `module load apptainer` clusters are found. This works because `_login_env(*modules)` is variadic (as at :1228).
  - If `_container_exec` raises or returns `None`, keep the existing error text with "singularity" replaced by "apptainer or singularity".
- `Features.py:1040`: replace `"singularity"` with `_container_exec()`, imported from `.Setup`. If that import is circular (Setup does not import Features today; confirm with `grep -n "Features" src/RareCollab/Setup.py`), move `_container_exec` and `_login_env` into `_lib/_container.py` and import them from there in both modules.
- `CheckRequiredTools` (`Setup.py:316`): replace the `"singularity"` entry with a check that passes if `shutil.which("apptainer") or shutil.which("singularity")` finds a binary. Print the key as `apptainer/singularity`, and use the install hint `"conda install -y -c conda-forge apptainer"`.
- `PrepareSingularityImages` :75-80: the `var/singularity/mnt` session-dir fix applies only to SingularityCE conda installs. Run it only when `Path(singularity_bin).name == "singularity"`.

Test `tests/test_container_exec.py`. With `monkeypatch` on `shutil.which` and `_login_env` (returning `{}`):
- Both binaries present → `_container_exec()` returns the apptainer path.
- Only singularity present → returns the singularity path.
- Passing `container_exec="/x/apptainer"` returns it unchanged.

### Step 8c — Deferred package upgrades ledger (on `modernize`, docs only)

Create `docs/TODO-package-upgrades.md` with exactly this content, and commit it as `Add deferred package-upgrade ledger`:

```markdown
# Deferred package upgrades

Package upgrades left out of the modernize branch because each one changes
pipeline output or needs new reference data. Every item needs a two-copy
HPC comparison (`scripts/compare_runs.py`) plus the top-k eval before merge.

| Package | Now | Target | Blocker | Done when |
|---|---|---|---|---|
| pandas | `>=2.3.3,<3.0` | 3.1.x | pandas 3 defaults to the `str` dtype and copy-on-write; chained assignment (`df[col][mask] = x`) silently stops writing. Audit every `.loc`/chained write in `src/` | `pytest -W error::FutureWarning` clean on pandas 2.3.3, then `compare_runs.py` exit 0 on pandas 3 |
| Ensembl VEP container | `release_104.3` (`Setup.py` `PrepareSingularityImages`) | `release_116.x` | VEP cache in the reference bundle is tied to the release; new consequence/annotation fields feed the MoE features | New reference bundle with a matching cache; MoE revalidated (or retrained) on labeled cases |
| MoE checkpoint `MoE_finalized.pt` | trained on VEP 104 features | retrained | Depends on the VEP row | Top-1/5/10 ≥ current on held-out labeled cases |
| pyranges1 | `>=1.3.4,<1.5` | 1.5.x | 1.5 needs `gtfreader>=0.3.1`, which has no wheels (needs a Rust toolchain to build) | `gtfreader` publishes cp314/abi3 wheels for linux-64 and linux-aarch64 |
| phrank | 1.6 (2018, sdist only) | maintained implementation | `phrank-py` (Rust) has a different API (cohort pairwise via Phenopackets) and no cp314 or aarch64 wheels | A drop-in that reproduces `_phrank_worker.PHRANK_SCORING` outputs byte-for-byte on a fixture |
| torch | PyPI CUDA wheel (~3 GB `nvidia-*`) on linux-64 | `pytorch-cpu` everywhere, or ONNX Runtime | MoE runs fp16 autocast on CUDA; CPU fp32 shifts logits slightly, so near-tied ranks can reorder | `compare_runs.py` on `Diagnostic_results/DNA_MoE` within rtol 1e-3, with no candidate-set change |
| bioconductor-fraser | `>=2.2` (resolves 2.6.1) | pin exact | 2.x minor releases may change result columns (`Setup.CheckRequiredTools` requires ≥1.99) | FRASER output column set unchanged on an RNA fixture |
| Apptainer | resolved before SingularityCE (EOL 4.6.0) | drop the SingularityCE path | HPC may still ship only `singularity` | HPC provides `apptainer`; remove the `singularity` fallback and the `var/singularity/mnt` workaround |
| llama.cpp container | pinned `server-cuda-b<N>` | track releases | Template/grammar behavior changes between builds | H3 JSON checks pass on the new tag |
```

This step has no code changes and no gate beyond `prek run --all-files`.

### Step 8d — `AGENTS.md` (on `modernize`, docs only)

Append the block below to the end of `/work/.worktrees/modernize/AGENTS.md`, which Step 0 created. Do this after Step 8 lands, so the names it cites exist. Commit as `Extend AGENTS.md with project map`.

```markdown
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
- Vendored skills in `.agents/skills/` (ponytail, pstack, archify). Read matching `SKILL.md` first. Don't edit vendored files.
- Rust only if py-spy shows one Python fn ≥ 20 % wall. Library first.
```

Gate: `prek run --all-files` passes.

### Step 9 — Box end-to-end check

Run in `/work/.worktrees/modernize` with `RARECOLLAB_LLM_REPLAY` unset:
- `just ci` passes.
- `grep -rni ollama src README.md` returns nothing.
- `grep -rn "requests.post" src` returns only `_lib/_llm.py`.
- `pixi run -e dev python -c "import RareCollab; RareCollab.InSilicoAgent.ShowPrompt()"` prints the prompt, so imports resolve and the module loads.

### Step 10 — Rust decision (after H4)

- Act only if the H4 `py-spy` profile shows one Python function, excluding subprocess waits (bcftools/gatk/VEP/R) and HTTP waits, taking ≥ 20 % of total wall time.
- Candidates are `_aim_bin/feature/scoring.apply_curate_scores` (:17), `apply_conservation_scores` (:62), and `_aim_bin/annotation/annotation_pipeline.py:319-347`.
- Order of preference:
  1. A vectorized pandas/numpy rewrite.
  2. PyO3 + maturin crate under `rust/`, only if the hot code is a pure scalar loop after lifting the pandas parts out. It needs a differential test against the Python function on synthetic inputs.
- If nothing crosses 20 %, report `no Rust: top Python frame <name> at <pct>%`.

## Critical files & anchors

| File | Anchor | Why |
|---|---|---|
| `src/RareCollab/Setup.py` | `CheckLLMServer` :937, `OLLAMA_CONTAINER` :1127, sbatch body :1249-1277, `LaunchLocalLLMServer` :1406-1484, `LLMConfig` :1533 | entire backend cutover |
| `src/RareCollab/PhenotypeAgent.py` | `literature_fetch_one` :1072-1092 | TSV not JSON → `json_mode=False`, or the grammar breaks it |
| `src/RareCollab/DiagnosticEngine.py` | :418-432 | only pyranges use; column names `Start_b`/`End_b`/`strand` must survive |
| `src/RareCollab/_lib/_hpo_sim_worker.py` | `_init_worker` :37, `HPO_SIM` :180-309 | hoist; copy before mutate |
| `src/RareCollab/Features.py` | `CONVERT_GVCF` :177-196 | `step1` must stay indexed; only `step1_1` goes |

## Verification

**Box:** Steps 1–9 gates. Final proof is Step 9 in `/work/.worktrees/modernize`.

**HPC (user).** Two copies side by side: `git clone <repo> rc-main` (branch `main`) and `git clone <repo> rc-new -b modernize`. Same samplesheet and `ref_dir`. Copy `rc-new/scripts/run_demo.py` and `rc-new/scripts/compare_runs.py` into `rc-main/scripts/`.

| # | Where | Command | Expected |
|---|---|---|---|
| H1 | `rc-main` | `Setup.LaunchLLMServer(...)` (Ollama, gpt-oss:20b), then `python scripts/run_demo.py --samplesheet S --ref-dir R --work-dir /scratch/wd-main --llm-url <url>` in the user's existing env | `/scratch/wd-main/timings.json` exists |
| H0 | `rc-new`, GPU node | `pixi install -e hpc`; `pixi run -e hpc python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"`; `nvidia-smi` | `True 13.x`; driver ≥ 580 (CUDA 13 wheel). If `False`, MoE runs fp32 on CPU and H2 shows MoE `DIFF` |
| H2 | `rc-new` | Login node: `singularity_images = Setup.PrepareSingularityImages(ref_dir)`, `llm_model = Setup.DownloadLLMModel(f"{ref_dir}/llm")` (17.6 GB, Mainline_Support layout). Then `Setup.LaunchLLMServer(llm_model, partition=..., container=singularity_images.llm, num_parallel=2)`, then `pixi run -e hpc just record S R /scratch/wd-new <url>`, then `pixi run -e hpc just compare /scratch/wd-main /scratch/wd-new` | Exit 0: no `DIFF` in any non-LLM file (features, MoE, candidates) after the format, pyranges1, HPO_SIM, vectorize and bcftools changes. Timings ratio ≤ 1.0 for `Features.ProcessVCF`, `Features.GenerateFeatures`, `DiagnosticEngine.MoE` |
| H3 | `rc-new` | Inspect 5 files from each of `AgentEvaluation/HPO_Agent`, `OMIM_Agent`, `Agents/InSilico`, `Agents/Database` | Valid JSON with the agent's keys (`Conclusion`/`Reasoning` etc.); no `<think>` or chain-of-thought text in values; the SLURM job log `<log_dir>/llm_server.log` shows `n_parallel = 2`, the `inkling2_loop` architecture, and no grammar errors |
| H4 | `rc-new` | `just profile S R /scratch/wd-prof <url>` | `profile.svg`, input to Step 10 |
| H5 | both | On the user's solved cases: rank of the known causal gene in each copy's `Integration.Review` CSVs, 5 repeats of `rc-new` | The user decides whether to push. Reference: the published gpt-oss-20B result is top-1/5/10 = 62/90/94 % on UDN |

Replays: `RARECOLLAB_LLM_REPLAY=/scratch/wd-new/llm-recordings just run ...` reproduces H2's LLM outputs exactly after any later code fix. Recordings contain patient data and stay on the HPC; box tests use synthetic data only.

## Assumptions & contingencies

- gpt-oss and Ollama are dropped entirely. Inkling-2-Mini `UD-Q4_K_XL` is the only default model. Old notebooks fail with a `KeyError: 'base_url'`.
- `response_format: json_object` is assumed to work with Inkling's chat template in llama.cpp. If H3 shows empty or truncated JSON, or `llama-server.log` reports grammar errors, delete the `response_format` line in `generate` and rely on the callers' existing retries.
- If `llama-server.log` reports an unknown model architecture for Inkling, set `LLAMACPP_CONTAINER` to the newest `server-cuda-b<N>` and retry once. If it still fails, report it; do not reintroduce gpt-oss.
- `ctx_per_slot=32768` is assumed to cover the longest prompt (literature, up to 50 records). If `llama-server.log` shows `context shift` or `prompt too long`, raise it to 65536. That is 2 × 64k on the A100 alongside the 17.6 GB weights.
- pandas stays `<3.0`. A pandas 3 migration is a separate project.
