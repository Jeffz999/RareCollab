# Deferred package upgrades

Package upgrades left out of the modernize branch because each one changes
pipeline output or needs new reference data. Every item needs a two-copy
HPC comparison (`scripts/compare_runs.py`) plus the top-k eval before merge.

| Package | Now | Target | Blocker | Done when |
|---|---|---|---|---|
| pandas | `>=2.3.3,<3.0` | 3.1.x | pandas 3 defaults to the `str` dtype and copy-on-write; chained assignment (`df[col][mask] = x`) silently stops writing. Audit every `.loc`/chained write in `src/` | `pytest -W error::FutureWarning` clean on pandas 2.3.3, then `compare_runs.py` exit 0 on pandas 3 |
| Ensembl VEP container | `release_104.3` (`Setup.py` `PrepareSingularityImages`) | `release_116.x` | VEP cache in the reference bundle is tied to the release; new consequence/annotation fields feed the MoE features | New reference bundle with a matching cache; MoE revalidated (or retrained) on labeled cases |
| MoE checkpoint `MoE_finalized.pt` | trained on VEP 104 features | retrained | Depends on the VEP row | Top-1/5/10 ≥ current on held-out labeled cases |
| pyranges1 | `==1.3.4` | 1.5.x | 1.3.5+ needs `gtfreader`, a Cython extension with no cp314 wheels (cibuildwheel builds cp312/cp313 only), so install needs a C compiler on the HPC | `gtfreader` publishes cp314 wheels for linux-64 and linux-aarch64 |
| phrank | 1.6 (2018, sdist only) | maintained implementation | `phrank-py` (Rust) has a different API (cohort pairwise via Phenopackets) and no cp314 or aarch64 wheels | A drop-in that reproduces `_phrank_worker.PHRANK_SCORING` outputs byte-for-byte on a fixture |
| torch | PyPI CUDA wheel (~3 GB `nvidia-*`) on linux-64 | `pytorch-cpu` everywhere, or ONNX Runtime | MoE runs fp16 autocast on CUDA; CPU fp32 shifts logits slightly, so near-tied ranks can reorder | `compare_runs.py` on `Diagnostic_results/DNA_MoE` within rtol 1e-3, with no candidate-set change |
| bioconductor-fraser | `>=2.2` (resolves 2.6.1) | pin exact | 2.x minor releases may change result columns (`Setup.CheckRequiredTools` requires ≥1.99) | FRASER output column set unchanged on an RNA fixture |
| Apptainer | resolved before SingularityCE (EOL 4.6.0) | drop the SingularityCE path | HPC may still ship only `singularity` | HPC provides `apptainer`; remove the `singularity` fallback and the `var/singularity/mnt` workaround |
| llama.cpp container | pinned `server-cuda-b<N>` | track releases | Template/grammar behavior changes between builds | H3 JSON checks pass on the new tag |
