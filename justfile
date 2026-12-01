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
    pixi run -e hpc python scripts/compare_runs.py {{a}} {{b}}

profile samplesheet ref_dir work_dir llm_url:
    pixi run -e hpc py-spy record --subprocesses -o {{work_dir}}/profile.svg -- python scripts/run_demo.py --samplesheet {{samplesheet}} --ref-dir {{ref_dir}} --work-dir {{work_dir}} --llm-url {{llm_url}}
