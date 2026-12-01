"""Run the README DNA-only RareCollab path end to end and record timings.

Uses only public functions that also exist on the original ``main`` checkout,
so the same file can be copied there to produce a comparison tree.
Writes ``<work-dir>/timings.json``.
"""

import argparse
import inspect
import json
import os
import time
from pathlib import Path


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--samplesheet", required=True)
    p.add_argument("--ref-dir", required=True)
    p.add_argument("--work-dir", required=True)
    p.add_argument("--llm-url", required=True)
    p.add_argument("--out-dir", default=None, help="default: <work-dir>/integrated")
    p.add_argument("--ref-ver", default="hg38")
    p.add_argument("--model", default=None, help="default: Setup.LLMConfig default")
    p.add_argument("--num-parallel", type=int, default=2)
    p.add_argument("--temperature", type=float, default=0.7)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    from RareCollab import (
        DatabaseAgent,
        DiagnosticEngine,
        Features,
        InSilicoAgent,
        Integration,
        PhenotypeAgent,
        Setup,
    )

    work_dir = args.work_dir
    ref_dir = args.ref_dir
    ref_ver = args.ref_ver
    out_dir = args.out_dir or os.path.join(work_dir, "integrated")
    ncbi_email = os.environ.get("NCBI_EMAIL") or None
    ncbi_key = os.environ.get("NCBI_API_KEY") or None
    timings = {}
    t_start = time.perf_counter()

    def timed(fn, *a, **kw):
        name = f"{fn.__module__.rsplit('.', 1)[-1]}.{fn.__name__}"
        t0 = time.perf_counter()
        result = fn(*a, **kw)
        timings[name] = time.perf_counter() - t0
        return result

    references = timed(Setup.ResolveReferenceInputs, ref_dir=ref_dir, ref_ver=ref_ver)
    fasta_references = timed(Setup.BuildReferenceIndex, ref_dir=ref_dir, ref_ver=ref_ver)
    singularity_images = timed(Setup.PrepareSingularityImages, ref_dir=ref_dir)
    samplesheet = timed(Setup.LoadSamplesheet, csv_path=args.samplesheet, fulfill_empty_hpo=False)
    config = timed(Setup.RecommendWorkerConfig, samplesheet)

    samplesheet = timed(
        Features.ProcessVCF,
        samplesheet,
        config=config,
        work_dir=work_dir,
        references=references,
        fasta_references=fasta_references,
        overwrite=False,
    )
    samplesheet = timed(
        Features.GenerateFeatures,
        samplesheet,
        work_dir=work_dir,
        references=references,
        fasta_references=fasta_references,
        singularity_images=singularity_images,
        ref_ver=ref_ver,
        config=config,
        overwrite=False,
    )

    samplesheet = timed(
        DiagnosticEngine.MoE, samplesheet=samplesheet, work_dir=work_dir, references=references
    )
    samplesheet = timed(
        DiagnosticEngine.Candidates,
        samplesheet=samplesheet,
        work_dir=work_dir,
        config=config,
        overwrite=False,
    )

    params = inspect.signature(Setup.LLMConfig).parameters
    model = args.model or params["model_name"].default
    timed(Setup.CheckLLMServer, args.llm_url, model)
    url_key = "base_url" if "base_url" in params else "ollama_url"
    llm_config = timed(
        Setup.LLMConfig,
        model_name=model,
        num_parallel=args.num_parallel,
        temperature=args.temperature,
        **{url_key: args.llm_url},
    )

    samplesheet = timed(
        DatabaseAgent.RunAgent,
        samplesheet=samplesheet,
        work_dir=work_dir,
        references=references,
        llm_config=llm_config,
        ncbi_email=ncbi_email,
        ncbi_api_key=ncbi_key,
        config=config,
        overwrite=False,
    )
    samplesheet = timed(
        InSilicoAgent.RunAgent,
        samplesheet=samplesheet,
        work_dir=work_dir,
        llm_config=llm_config,
        overwrite=False,
    )
    samplesheet = timed(
        PhenotypeAgent.Preprocessing,
        samplesheet=samplesheet,
        work_dir=work_dir,
        references=references,
        overwrite=False,
    )
    for fn in (PhenotypeAgent.RunAgent_HPO, PhenotypeAgent.RunAgent_OMIM):
        samplesheet = timed(
            fn, samplesheet=samplesheet, work_dir=work_dir, llm_config=llm_config, overwrite=False
        )
    samplesheet = timed(
        PhenotypeAgent.RunAgent_Literature,
        samplesheet=samplesheet,
        work_dir=work_dir,
        llm_config=llm_config,
        ncbi_email=ncbi_email,
        ncbi_api_key=ncbi_key,
        overwrite=False,
    )

    timed(
        Integration.Review,
        samplesheet=samplesheet,
        work_dir=work_dir,
        fasta_references=fasta_references,
        output_path=out_dir,
        overwrite=False,
    )

    timings["total"] = time.perf_counter() - t_start
    Path(work_dir, "timings.json").write_text(json.dumps(timings, indent=2))


if __name__ == "__main__":
    main()
