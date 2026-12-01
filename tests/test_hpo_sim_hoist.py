"""HPO_SIM with hoisted reference tables must match the per-sample loader on main."""

import importlib.util
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pyreadr

REPO = Path(__file__).resolve().parents[1]


def _load(name, path):
    # By file path: importing RareCollab._lib would run the package __init__,
    # which pulls in every heavy pipeline module.
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


new = _load("_hpo_sim_worker_new", REPO / "src/RareCollab/_lib/_hpo_sim_worker.py")

OBO = """format-version: 1.2
ontology: hp

[Term]
id: HP:0000001
name: All

[Term]
id: HP:0000118
name: Phenotypic abnormality
is_a: HP:0000001

[Term]
id: HP:0000707
name: Abnormality of the nervous system
is_a: HP:0000118

[Term]
id: HP:0001250
name: Seizure
is_a: HP:0000707

[Term]
id: HP:0000478
name: Abnormality of the eye
is_a: HP:0000118

[Term]
id: HP:0000505
name: Visual impairment
is_a: HP:0000478
"""

HGMD = (
    "acc_num\tphen_id\tgene_sym\thpo_id\n"
    "CM001\t1\tGENEA\tHP:0001250\n"
    "CM001\t1\tGENEA\tHP:0000505\n"
    "CM002\t2\tGENEB\tHP:0000478\n"
)

OMIM = (
    "# synthetic OMIM phenotype table\n"
    "OMIM_ID\tDiseaseName\tHPO_ID\n"
    "OMIM:100001\tDisease One\tHP:0001250\n"
    "OMIM:100001\tDisease One\tHP:0000707\n"
    "OMIM:100002\tDisease Two\tHP:0000505\n"
)


def _load_main_module(tmp_path):
    src = subprocess.run(
        # b8ff376 = last commit before modernization (tag `baseline`); ancestor of every branch.
        ["git", "show", "b8ff376:src/RareCollab/_lib/_hpo_sim_worker.py"],
        cwd=REPO,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    path = tmp_path / "_hpo_sim_worker_main.py"
    path.write_text(src)
    return _load("_hpo_sim_worker_main", path)


def _references(tmp_path, hgmd_text):
    ref_dir = tmp_path / "refs"
    ref_dir.mkdir()
    obo = ref_dir / "hp.obo"
    obo.write_text(OBO)
    hgmd = ref_dir / "hgmd_phen.tsv"
    hgmd.write_text(hgmd_text)
    pheno = ref_dir / "omim_pheno.tsv"
    pheno.write_text(OMIM)
    genemap2 = ref_dir / "genemap2.rds"
    pyreadr.write_rds(
        str(genemap2),
        pd.DataFrame(
            {
                "Pheno_ID": ["OMIM:100001", "OMIM:100002"],
                "Approved_Gene_Symbol": ["GENEA", "GENEB"],
                "Ensembl_Gene_ID": ["ENSG00000000001", "ENSG00000000002"],
                "Entrez_Gene_ID": ["1001", "1002"],
            }
        ),
    )
    return SimpleNamespace(
        omim=SimpleNamespace(
            omim_obo=obo,
            omim_hgmd_phen=hgmd,
            omim_pheno=pheno,
            omim_genemap2=genemap2,
        )
    )


def _run_both(tmp_path, hgmd_text):
    references = _references(tmp_path, hgmd_text)
    hpo_path = tmp_path / "patient.hpo"
    hpo_path.write_text("HP:0001250\nHP:0000505\n")
    hpo_resources = new.prepare_hpo_resources(references)
    tables = new.prepare_hpo_sim_tables(references, hpo_resources["hpo_ontology"])

    old = _load_main_module(tmp_path)
    old_cz, old_dx = old.HPO_SIM(hpo_path, "S1", tmp_path / "old", references, hpo_resources)
    new_cz, new_dx = new.HPO_SIM(
        hpo_path, "S1", tmp_path / "new", references, hpo_resources, tables
    )
    # Second sample reuses the same tables: hoisted frames must not be mutated.
    again_cz, again_dx = new.HPO_SIM(
        hpo_path, "S1", tmp_path / "again", references, hpo_resources, tables
    )
    return tables, (old_cz, old_dx), (new_cz, new_dx), (again_cz, again_dx)


def test_hoisted_outputs_match_main(tmp_path):
    _, old, hoisted, again = _run_both(tmp_path, HGMD)
    for o, n, a in zip(old, hoisted, again, strict=True):
        assert o.read_bytes() == n.read_bytes() == a.read_bytes()
    cz = pd.read_csv(hoisted[0], sep="\t")
    assert len(cz) == 2
    assert len(pd.read_csv(hoisted[1], sep="\t")) == 2


def test_empty_hgmd_writes_header_only(tmp_path):
    header = "acc_num\tphen_id\tgene_sym\thpo_id\n"
    tables, old, hoisted, again = _run_both(tmp_path, header)
    for o, n, a in zip(old, hoisted, again, strict=True):
        assert o.read_bytes() == n.read_bytes() == a.read_bytes()
    assert tables["hgmd_grouped"] is None
    cz = pd.read_csv(hoisted[0], sep="\t")
    assert cz.empty
    assert list(cz.columns) == [
        "acc_num",
        "phen_id",
        "gene_sym",
        "HPO",
        "HPO_list",
        "Similarity_Score",
    ]
