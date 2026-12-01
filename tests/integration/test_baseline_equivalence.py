"""Differential tests: modernized `_lib` workers against the pre-modernization code.

The baseline commit b8ff376 is the last one before modernization. Its worker
modules are loaded from `git show` and run next to the current modules on the
same synthetic inputs. Every output file must match byte for byte (gzip files
are compared after decompression, because gzip headers carry a timestamp).

Only three worker modules changed logic beyond formatting (checked by
formatting the baseline with the project's ruff config and diffing):
`_hpo_sim_worker` (reference tables hoisted out of the per-sample call),
`_join_phrank_worker` (varId stripping vectorised) and `_merge_worker`
(`hgmd_rs` parsing vectorised).
"""

import gzip
import importlib.util
import io
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyreadr
import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

REPO = Path(__file__).resolve().parents[2]
BASELINE = "b8ff376"  # last commit before modernization
LIB = REPO / "src/RareCollab/_lib"

SETTINGS = settings(
    max_examples=25,
    deadline=None,
    derandomize=True,
    database=None,
    suppress_health_check=list(HealthCheck),
)


def _load(name, path):
    # By file path: importing RareCollab._lib would run the package __init__,
    # which pulls in every heavy pipeline module.
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def old(tmp_path_factory):
    """Baseline worker modules, keyed by short name."""
    root = tmp_path_factory.mktemp("baseline")
    mods = {}
    for short, fname in [
        ("hpo", "_hpo_sim_worker"),
        ("join", "_join_phrank_worker"),
        ("merge", "_merge_worker"),
    ]:
        src = subprocess.run(
            ["git", "show", f"{BASELINE}:src/RareCollab/_lib/{fname}.py"],
            cwd=REPO,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        path = root / f"{fname}_baseline.py"
        path.write_text(src)
        mods[short] = _load(f"{fname}_baseline", path)
    return SimpleNamespace(**mods)


@pytest.fixture(scope="module")
def new():
    return SimpleNamespace(
        hpo=_load("_hpo_sim_worker_cur", LIB / "_hpo_sim_worker.py"),
        join=_load("_join_phrank_worker_cur", LIB / "_join_phrank_worker.py"),
        merge=_load("_merge_worker_cur", LIB / "_merge_worker.py"),
    )


def _outcome(fn):
    """Result of fn(), or the exception type: baseline and current must agree on both."""
    try:
        return ("ok", fn())
    except Exception as exc:  # noqa: BLE001 - the type itself is the observable
        return ("error", type(exc).__name__)


def _read(path):
    path = Path(path)
    data = path.read_bytes()
    return gzip.decompress(data) if path.suffix == ".gz" else data


# ======================================================================
# HPO_SIM
# ======================================================================
TERMS = [
    "HP:0000118",
    "HP:0000707",
    "HP:0001250",
    "HP:0000478",
    "HP:0000505",
    "HP:0000510",
    "HP:0001263",
    "HP:0002133",
    "HP:0000924",
    "HP:0000925",
]
_PARENT = {
    "HP:0000118": "HP:0000001",
    "HP:0000707": "HP:0000118",
    "HP:0001250": "HP:0000707",
    "HP:0000478": "HP:0000118",
    "HP:0000505": "HP:0000478",
    "HP:0000510": "HP:0000505",
    "HP:0001263": "HP:0000707",
    "HP:0002133": "HP:0001250",
    "HP:0000924": "HP:0000118",
    "HP:0000925": "HP:0000924",
}
OBO = (
    "format-version: 1.2\nontology: hp\n\n[Term]\nid: HP:0000001\nname: All\n\n"
    + "".join(f"[Term]\nid: {t}\nname: Term {t[-4:]}\nis_a: {p}\n\n" for t, p in _PARENT.items())
    + "[Term]\nid: HP:0009999\nname: Retired\nis_obsolete: true\n\n"
)
UNKNOWN_TERM = "HP:7777777"
OMIM_IDS = [f"OMIM:10000{i}" for i in range(1, 5)]
GENES = ["GENEA", "GENEB", "GENEC", "GENED"]


def _hpo_references(root, hgmd_rows, omim_rows, genemap_rows):
    ref = root / "refs"
    ref.mkdir()
    (ref / "hp.obo").write_text(OBO)
    pd.DataFrame(hgmd_rows, columns=["acc_num", "phen_id", "gene_sym", "hpo_id"]).to_csv(
        ref / "hgmd_phen.tsv", sep="\t", index=False
    )
    body = pd.DataFrame(omim_rows, columns=["OMIM_ID", "DiseaseName", "HPO_ID"]).to_csv(
        sep="\t", index=False
    )
    (ref / "omim_pheno.tsv").write_text("# synthetic OMIM phenotype table\n" + body)
    pyreadr.write_rds(
        str(ref / "genemap2.rds"),
        pd.DataFrame(
            genemap_rows,
            columns=["Pheno_ID", "Approved_Gene_Symbol", "Ensembl_Gene_ID", "Entrez_Gene_ID"],
        ),
    )
    return SimpleNamespace(
        omim=SimpleNamespace(
            omim_obo=ref / "hp.obo",
            omim_hgmd_phen=ref / "hgmd_phen.tsv",
            omim_pheno=ref / "omim_pheno.tsv",
            omim_genemap2=ref / "genemap2.rds",
        )
    )


def _hpo_files(root, patient_texts):
    paths = []
    for i, text in enumerate(patient_texts):
        p = root / f"patient{i}.hpo"
        p.write_text(text)
        paths.append((f"S{i}", p))
    return paths


def _check_hpo_samples(old, new, root, references, samples):
    """Run all samples through one worker init of the current code; compare each to baseline."""
    old_res = old.hpo.prepare_hpo_resources(references)
    new.hpo._init_worker(references)  # builds ontology + hoisted tables once
    first = {}
    # Interleave: forward, then backward, so a mutation by any sample would reach the others.
    order = list(samples) + list(reversed(samples))
    for n, (sid, hpo_path) in enumerate(order):
        old_out = _outcome(
            lambda sid=sid, hpo_path=hpo_path: tuple(
                _read(p)
                for p in old.hpo.HPO_SIM(hpo_path, sid, root / "old" / str(n), references, old_res)
            )
        )
        new_out = _outcome(
            lambda sid=sid, hpo_path=hpo_path: tuple(
                _read(p)
                for p in new.hpo._hpo_sim_worker_run(hpo_path, sid, root / "new" / str(n), True)
            )
        )
        assert new_out == old_out, f"sample {sid} (pass {n}) diverged from baseline"
        # Reprocessing a sample after others ran must reproduce its first result.
        assert first.setdefault(sid, new_out) == new_out
    return first


_hpo_term = st.sampled_from([*TERMS, UNKNOWN_TERM, None])
_hgmd_row = st.tuples(
    st.sampled_from(["CM001", "CM002", "CM003", None]),
    st.sampled_from([1, 2, 3, None]),
    st.sampled_from([*GENES[:3], None]),
    _hpo_term,
)
_omim_row = st.tuples(
    st.sampled_from(OMIM_IDS),
    st.sampled_from(["Disease One", "Disease, Two", "Disease Three"]),
    _hpo_term,
)
_genemap_row = st.tuples(
    st.sampled_from([*OMIM_IDS, "OMIM:999999"]),
    st.sampled_from(GENES),
    st.sampled_from(["ENSG00000000001", "ENSG00000000002"]),
    st.sampled_from(["1001", "1002"]),
)
_patient_line = st.sampled_from([*TERMS, UNKNOWN_TERM, "junk", "", "HP:0001250\tSeizure", "HP:12"])
_patient = st.lists(_patient_line, max_size=5).map(lambda ls: "\n".join(ls) + "\n")


@SETTINGS
@given(
    hgmd=st.lists(_hgmd_row, max_size=12),
    omim=st.lists(_omim_row, min_size=1, max_size=12),
    genemap=st.lists(_genemap_row, min_size=1, max_size=6),
    patients=st.lists(_patient, min_size=2, max_size=4),
)
def test_hpo_sim_many_samples_one_init_matches_baseline(old, new, hgmd, omim, genemap, patients):
    # All-missing hpo_id is a known intended divergence, covered by its own test below.
    assume(not hgmd or any(row[3] is not None for row in hgmd))
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        references = _hpo_references(root, hgmd, omim, genemap)
        samples = _hpo_files(root, patients)
        _check_hpo_samples(old, new, root, references, samples)


def test_hpo_sim_realistic_cohort_scores_are_ranked_and_match_baseline(old, new, tmp_path):
    hgmd = [
        ("CM001", 1, "GENEA", "HP:0001250"),
        ("CM001", 1, "GENEA", "HP:0002133"),
        ("CM002", 2, "GENEB", "HP:0000505"),
        ("CM002", 2, "GENEB", "HP:0000510"),
        ("CM003", 3, "GENEC", "HP:0000925"),
        ("CM003", 3, "GENEC", None),
        ("CM003", 3, "GENEC", "HP:0000925"),  # duplicate row
    ]
    omim = [
        ("OMIM:100001", "Disease One", "HP:0001250"),
        ("OMIM:100001", "Disease One", "HP:0001250"),  # duplicate
        ("OMIM:100002", "Disease Two", "HP:0000505"),
        ("OMIM:100003", "Disease Three", "HP:0000925"),
    ]
    genemap = [
        ("OMIM:100001", "GENEA", "ENSG00000000001", "1001"),
        ("OMIM:100002", "GENEB", "ENSG00000000002", "1002"),
        ("OMIM:100003", "GENEC", "ENSG00000000001", "1001"),
        ("OMIM:100003", "GENEC", "ENSG00000000001", "1001"),  # duplicate
    ]
    references = _hpo_references(tmp_path, hgmd, omim, genemap)
    samples = _hpo_files(
        tmp_path,
        [
            "HP:0001250\nHP:0002133\n",  # neuro patient
            "HP:0000505\n\n",  # eye patient
            "not an hpo line\n",  # no valid term: falls back to the root term
            "HP:7777777\n",  # term outside the ontology
        ],
    )
    results = _check_hpo_samples(old, new, tmp_path, references, samples)
    neuro_cz = pd.read_csv(tmp_path / "new" / "0" / "features" / "S0" / "S0-cz", sep="\t")
    # Users see the best-matching gene first.
    assert neuro_cz["gene_sym"].iloc[0] == "GENEA"
    assert neuro_cz["Similarity_Score"].is_monotonic_decreasing
    eye_dx = pd.read_csv(tmp_path / "new" / "1" / "features" / "S1" / "S1-dx", sep="\t")
    assert eye_dx["Disease_Name"].iloc[0] == "Disease Two"
    assert set(results) == {"S0", "S1", "S2", "S3"}


def test_hpo_sim_header_only_hgmd_matches_baseline(old, new, tmp_path):
    omim = [("OMIM:100001", "Disease One", "HP:0001250")]
    genemap = [("OMIM:100001", "GENEA", "ENSG00000000001", "1001")]
    references = _hpo_references(tmp_path, [], omim, genemap)
    samples = _hpo_files(tmp_path, ["HP:0001250\n", "HP:0000505\n"])
    _check_hpo_samples(old, new, tmp_path, references, samples)


def test_hpo_sim_hgmd_with_every_hpo_id_missing_no_longer_crashes(old, new, tmp_path):
    """Intended divergence: baseline raised on an HGMD table whose hpo_id are all missing.

    The current code must finish, write no HGMD rows, and leave the OMIM output
    exactly as the baseline writes it for the same patient.
    """
    omim = [("OMIM:100001", "Disease One", "HP:0001250")]
    genemap = [("OMIM:100001", "GENEA", "ENSG00000000001", "1001")]
    hgmd = [("CM001", 1, "GENEA", None), ("CM002", 2, "GENEB", None)]
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    broken = _hpo_references(tmp_path / "a", hgmd, omim, genemap)
    clean = _hpo_references(tmp_path / "b", [], omim, genemap)
    hpo = tmp_path / "p.hpo"
    hpo.write_text("HP:0001250\n")

    res = old.hpo.prepare_hpo_resources(broken)
    assert (
        _outcome(lambda: old.hpo.HPO_SIM(hpo, "S0", tmp_path / "old_a", broken, res))[0] == "error"
    )

    new.hpo._init_worker(broken)
    cz, dx = new.hpo._hpo_sim_worker_run(hpo, "S0", tmp_path / "new", True)
    assert len(pd.read_csv(cz, sep="\t")) == 0

    clean_res = old.hpo.prepare_hpo_resources(clean)
    _, base_dx = old.hpo.HPO_SIM(hpo, "S0", tmp_path / "old_b", clean, clean_res)
    assert dx.read_bytes() == base_dx.read_bytes()


# ======================================================================
# JOIN_PHRANK -> MERGE_SCORES_BY_CHROMOSOME, chained like the pipeline
# ======================================================================
REF_VER = "hg38"
GENE_IDS = [f"ENSG{i:011d}" for i in range(1, 9)]  # first 5 are in the PPI network
N_NET = 5

# Score columns the merge step reads, minus the ones JOIN_PHRANK adds
# (c_*/nc_* expansions, CLASS, phrank).
FLAG_COLS = [
    "omimGeneFound",
    "omimVarFound",
    "hgmdGeneFound",
    "hgmdVarFound",
    "clinVarVarFound",
    "clinVarGeneFound",
    "dgvVarFound",
    "decipherVarFound",
]
FLOAT_COLS = [  # may hold NaN; filled from per-sample stats or feature_stats
    "GERPpp_RS",
    "LRT_score",
    "LRT_Omega",
    "phyloP100way_vertebrate",
    "gnomadGeneZscore",
    "gnomadGenePLI",
    "gnomadGeneOELof",
    "gnomadGeneOELofUpper",
    "CADD_phred",
    "CADD_PHRED",
    "DANN_score",
    "fathmm_MKL_coding_score",
    "M_CAP_score",
    "spliceAImax",
]
ZERO_FILL_COLS = [  # NaN means 0
    "hgmdSymptomScore",
    "omimSymMatchFlag",
    "hgmdSymMatchFlag",
    "clinVarSymMatchFlag",
    "omimSymptomSimScore",
    "hgmdSymptomSimScore",
    "ESP6500_AA_AF",
    "ESP6500_EA_AF",
]
LIST_COLS = [  # comma-joined per-transcript scores, "." / "-" mean missing
    "REVEL_score",
    "Polyphen2_HDIV_score",
    "Polyphen2_HVAR_score",
    "SIFT_score",
    "FATHMM_score",
    "MutationAssessor_score",
    "hom",
    "gnomadAF",
    "gnomadAFg",
]
STATS_COLS = [*FLOAT_COLS, "REVEL_score", "Polyphen2_HDIV_score", "Polyphen2_HVAR_score"]
STATS_COLS += ["SIFT_score", "FATHMM_score", "MutationAssessor_score"]
ALLELES = ["A", "C", "G", "T", "AT", "G", "CCA"]
CONSEQUENCES = [
    "missense_variant",
    "stop_gained&splice_region_variant",
    "frameshift_variant",
    "intron_variant",
    "splice_donor_variant&intron_variant",
]
HGMD_RS = ["0.5", "0.5,0.9", "-", "1e-05,2", 0.25, 3, 1e22, "7"]  # str, float and int cells


def _scores_table(rng, chrom, n, blank_cols):
    """One chromosome of synthetic VEP scores with duplicates, NaN and mixed cells."""
    base = [
        (int(rng.randint(100, 400)), ALLELES[rng.randint(0, 3)], ALLELES[rng.randint(3, 7)])
        for _ in range(max(1, n - n // 3))
    ]
    rows = []
    for k in range(n):
        pos, ref, alt = base[k % len(base)]  # duplicates: same variant, other transcript
        ref = ref[0] if ref == alt else ref
        stem = f"{chrom}_{pos}_{ref}_{alt}"
        suffix = ["", "_-", f"_ENST{k:05d}"][rng.randint(0, 3)]
        row = {
            "varId": stem + suffix,
            "varId_dash": f"{chrom}-{pos}-{ref}-{alt}",
            "geneEnsId": GENE_IDS[rng.randint(0, len(GENE_IDS))],
            "chrom": chrom,
            "pos": pos,
            "ref": ref,
            "alt": alt,
        }
        for c in FLAG_COLS:
            row[c] = int(rng.randint(0, 2))
        for c in ["clinvarNumP", "clinvarNumLP", "clinvarNumLB", "clinvarNumB"]:
            row[c] = int(rng.randint(0, 4))
        row["clinvarTotalNumVars"] = int(rng.randint(0, 9))  # 0 gives 0/0 and x/0
        for c in ["curationScoreHGMD", "curationScoreOMIM", "curationScoreClinVar"]:
            row[c] = ["Low", "Medium", "High"][rng.randint(0, 3)]
        row["conservationScoreDGV"] = ["Low", "Medium", "High"][rng.randint(0, 3)]
        row["conservationScoreGnomad"] = ["Low", "High", "-", np.nan][rng.randint(0, 4)]
        row["conservationScoreOELof"] = ["Low", "High", "-", np.nan][rng.randint(0, 4)]
        row["clin_code"] = [
            "Pathogenic",
            "Likely_benign",
            "Benign",
            "Conflicting_interpretations_of_pathogenicity",
            "Likely_pathogenic",
            "-",
            np.nan,
        ][rng.randint(0, 7)]
        row["clin_PLP_perc"] = [np.nan, 0.0, 0.5, 1.0][rng.randint(0, 4)]
        for c in FLOAT_COLS:
            row[c] = np.nan if rng.rand() < 0.3 else round(float(rng.rand() * 10), 4)
        for c in ZERO_FILL_COLS:
            row[c] = np.nan if rng.rand() < 0.4 else round(float(rng.rand()), 4)
        for c in LIST_COLS:
            kind = rng.randint(0, 5)
            if kind == 0:
                row[c] = np.nan
            elif kind == 1:
                row[c] = "-"
            elif kind == 2:
                row[c] = f"{rng.rand():.3f}"
            elif kind == 3:
                row[c] = f"{rng.rand():.3f},.,{rng.rand():.3f}"
            else:
                row[c] = f"{rng.rand():.3f},{rng.rand():.3f}"
        row["IMPACT"] = ["HIGH", "MODERATE", "LOW", "MODIFIER", np.nan][rng.randint(0, 5)]
        row["zyg"] = ["HET", "HOM", np.nan][rng.randint(0, 3)]
        row["Consequence"] = CONSEQUENCES[rng.randint(0, len(CONSEQUENCES))]
        row["hgmd_rs"] = HGMD_RS[rng.randint(0, len(HGMD_RS))] if rng.rand() < 0.8 else np.nan
        rows.append(row)
    df = pd.DataFrame(rows)
    for c in blank_cols:  # a whole column missing in this chromosome -> feature_stats fallback
        df[c] = np.nan
    return df


def _expansion_tables(rng, scores_by_chr, empty):
    """clin_c/clin_nc/hgmd_c/hgmd_nc keyed on real variants, plus decoys, plus empty tables."""
    variants = pd.concat(scores_by_chr.values())[["chrom", "pos", "ref", "alt"]].drop_duplicates()
    pick = variants.iloc[rng.permutation(len(variants))[: max(1, len(variants) // 2)]]
    exp = ["Del_to_Missense", "Different_pChange", "Same_pChange", np.nan]
    clin_c = pick.rename(columns={"chrom": "new_chr", "pos": "new_pos"}).reset_index(drop=True)
    clin_c["c_ClinVar_Exp"] = [exp[rng.randint(0, 4)] for _ in range(len(clin_c))]
    clin_c["c_isPLP"] = [bool(rng.randint(0, 2)) for _ in range(len(clin_c))]
    clin_c["c_isBLB"] = [bool(rng.randint(0, 2)) for _ in range(len(clin_c))]
    clin_c["c_CLNREVSTAT"] = [
        ["-", "practice_guideline", "criteria_provided,_single_submitter"][rng.randint(0, 3)]
        for _ in range(len(clin_c))
    ]
    clin_c = pd.concat([clin_c, clin_c.iloc[:1]], ignore_index=True)  # duplicate key

    def regions(prefix, extra):
        chroms = sorted(scores_by_chr)
        rows = []
        for ch in chroms:
            for start in (120, 150, 300):
                rows.append((ch, start, start + 60))
        rows.append((chroms[0], 130, 140))  # overlaps the first interval
        out = pd.DataFrame(rows, columns=["new_chr", "new_start", "new_stop"])
        for name, vals in extra.items():
            out[f"{prefix}{name}"] = [vals[rng.randint(0, len(vals))] for _ in range(len(out))]
        return out

    clin_nc = regions(
        "nc_",
        {
            "ClinVar_Exp": ["nonCoding"],
            "isPLP": [True, False],
            "isBLB": [True, False],
            "CLNREVSTAT": ["-", "reviewed_by_expert_panel"],
        },
    )
    hgmd_nc = regions("nc_", {"HGMD_Exp": ["nonCoding"], "RANKSCORE": [0.1, 0.8, 0.95]})
    hgmd_c = pick.iloc[::2].rename(columns={"chrom": "new_chr", "pos": "new_pos"})
    hgmd_c = hgmd_c.reset_index(drop=True)
    hgmd_c["c_HGMD_Exp"] = [
        ["Same_pChange", "Stop_Loss", "Start_Loss", "Del_to_Missense"][rng.randint(0, 4)]
        for _ in range(len(hgmd_c))
    ]
    hgmd_c["c_RANKSCORE"] = [round(float(rng.rand()), 3) for _ in range(len(hgmd_c))]
    hgmd_c["CLASS"] = [["DM", "DM?"][rng.randint(0, 2)] for _ in range(len(hgmd_c))]
    tables = {"clin_c": clin_c, "clin_nc": clin_nc, "hgmd_c": hgmd_c, "hgmd_nc": hgmd_nc}
    for name in empty:
        tables[name] = tables[name].iloc[:0]
    return tables


def _write_references(root, rng, tables, feature_cols):
    mod5 = root / "mod5"
    annot = root / "annot"
    expand = root / "expand" / REF_VER
    for d in (mod5, annot, expand):
        d.mkdir(parents=True)
    net = rng.rand(N_NET, N_NET).astype("float32")
    net = net / net.sum(axis=1, keepdims=True)
    np.savez(
        mod5 / "net_norm_cor_GeneID.npz", net_norm=net, cor_GeneID_arr=np.array(GENE_IDS[:N_NET])
    )
    stats_df = pd.DataFrame(
        {k: rng.rand(len(feature_cols)) * 5 for k in ["min", "max", "mean", "50%"]},
        index=feature_cols,
    )
    stats_df.to_csv(annot / "feature_stats.csv")
    (expand / f"simpleRepeats.{REF_VER}.bed").write_text(
        "1\t150\t200\n1\t120\t125\n2\t300\t330\nX\t1\t5\n"
    )
    for name, df in tables.items():
        df.to_csv(expand / f"{name}.tsv.gz", sep="\t", index=False)
    return SimpleNamespace(
        ref_mod5_diffusion_dir=mod5, ref_annot_dir=annot, ref_merge_expand_dir=root / "expand"
    )


def _write_sample_inputs(root, rng, sid, scores_by_chr, phrank_kind):
    d = root / "inputs" / sid
    d.mkdir(parents=True)
    scores, tiers = [], []
    for chrom, df in scores_by_chr.items():
        p = d / f"chr{chrom}.vep_scores.csv"
        df.to_csv(p, index=False)
        scores.append(p)
        ids = list(dict.fromkeys(df["varId"].str.split("_E").str[0].str.split("_-").str[0]))
        t = []
        for vid in ids[: max(1, len(ids) // 2)]:
            for _ in range(rng.randint(1, 3)):  # several transcripts per variant
                t.append(
                    {
                        "Uploaded_variation": vid,
                        "IMPACT.from.Tier": [np.nan, 2, 3, 4][rng.randint(0, 4)],
                        "TierAD": [np.nan, 1, 2, 3][rng.randint(0, 4)],
                        "TierAR": [np.nan, 1, 2, 3][rng.randint(0, 4)],
                        "TierAR.adj": [np.nan, 1, 2, 3][rng.randint(0, 4)],
                        "No.Var.HM": int(rng.randint(0, 3)),
                        "No.Var.H": int(rng.randint(0, 3)),
                        "No.Var.M": int(rng.randint(0, 3)),
                        "No.Var.L": int(rng.randint(0, 3)),
                        "AD.matched": [np.nan, 0, 1][rng.randint(0, 3)],
                        "AR.matched": [np.nan, 0, 1][rng.randint(0, 3)],
                        "recessive": [np.nan, 0, 1][rng.randint(0, 3)],
                        "dominant": [np.nan, 0, 1][rng.randint(0, 3)],
                    }
                )
        tp = d / f"chr{chrom}.Tier.v2.tsv"
        pd.DataFrame(t).to_csv(tp, sep="\t", index=False)
        tiers.append(tp)
    phrank = d / f"{sid}.phrank.txt"
    genes = [*GENE_IDS[:3], GENE_IDS[6], GENE_IDS[2]]  # in-network, off-network, duplicate
    phrank.write_text("".join(f"{g}\t{round(float(rng.rand() * 5), 3)}\n" for g in genes))
    merge_phrank = phrank
    if phrank_kind == "empty":  # PHRANK_SCORING wrote nothing for this patient
        merge_phrank = d / f"{sid}.empty.phrank.txt"
        merge_phrank.write_text("")
    return scores, tiers, phrank, merge_phrank


def _run_chain(mod, references, root, samples, tag):
    """join every chromosome of every sample, then merge each sample; one init per stage."""
    mod.join._init_join_phrank_worker(references, REF_VER)
    mod.merge._init_merge_worker(references, REF_VER)
    out = {}
    for sid, (scores, tiers, phrank, merge_phrank) in samples.items():
        work = root / tag
        joined = []
        for s in scores:
            joined.append(
                _outcome(
                    lambda s=s, sid=sid, phrank=phrank, work=work: mod.join._join_phrank_worker_run(
                        s, phrank, sid, work, references, REF_VER, True
                    )
                )
            )
        out[sid, "join"] = [(o[0], _read(o[1]) if o[0] == "ok" else o[1]) for o in joined]
        if any(o[0] != "ok" for o in joined):
            continue
        out[sid, "merge"] = _outcome(
            lambda sid=sid, tiers=tiers, joined=joined, phrank=merge_phrank, work=work: tuple(
                _read(p)
                for p in mod.merge._merge_worker_run(
                    sid, tiers, [o[1] for o in joined], phrank, work, references, REF_VER, True
                ).values()
            )
        )
    return out


def _check_chain(old, new, seed, n_variants, blank_cols, empty_tables, phrank_kinds):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        rng = np.random.RandomState(seed)
        chroms = [1, 2, 26]  # 26 = unmapped contigs, dropped from the matrix
        samples, tables = {}, None
        for i, kind in enumerate(phrank_kinds):
            by_chr = {
                c: _scores_table(rng, c, n_variants, blank_cols if c == 1 else []) for c in chroms
            }
            if tables is None:
                tables = _expansion_tables(rng, by_chr, empty_tables)
            samples[f"S{i}"] = _write_sample_inputs(root, rng, f"S{i}", by_chr, kind)
        references = _write_references(root, rng, tables, [*STATS_COLS, "spliceAImax"])
        got_old = _run_chain(old, references, root, samples, "old")
        got_new = _run_chain(new, references, root, samples, "new")
        assert got_new == got_old
        return got_new


@SETTINGS
@given(
    seed=st.integers(0, 2**31 - 1),
    n_variants=st.integers(2, 14),
    blank_cols=st.lists(
        st.sampled_from([*FLOAT_COLS, "SIFT_score", "hom"]), max_size=3, unique=True
    ),
    empty_tables=st.lists(
        st.sampled_from(["clin_nc", "hgmd_c", "hgmd_nc"]), max_size=3, unique=True
    ),
)
def test_join_then_merge_matches_baseline(old, new, seed, n_variants, blank_cols, empty_tables):
    got = _check_chain(old, new, seed, n_variants, blank_cols, empty_tables, ["full", "empty"])
    # The matrix a user feeds the model: one row per variant, no chr-26 rows.
    assert got["S0", "merge"][0] == "ok"
    matrix = pd.read_csv(io.BytesIO(got["S0", "merge"][1][0]), sep="\t", index_col=0)
    assert len(matrix) > 3
    assert not matrix.index.duplicated().any()
    assert not matrix.index.str.startswith("26").any()
    assert (matrix["diffuse_Phrank_STRING"] > 0).any()  # diffusion actually ran
    assert got["S1", "merge"][0] == "ok"
    empty = pd.read_csv(io.BytesIO(got["S1", "merge"][1][0]), sep="\t", index_col=0)
    assert (empty["diffuse_Phrank_STRING"] == 0).all()  # empty phrank -> constant 0
    assert matrix["hgmd_rs"].notna().all()


def test_hgmd_rs_mixed_cell_types_match_baseline_end_to_end(old, new):
    """Fixed seed that mixes str, float, int and missing hgmd_rs cells in one column."""
    got = _check_chain(old, new, 7, 14, [], [], ["full"])
    assert got["S0", "merge"][0] == "ok"
    matrix = pd.read_csv(io.BytesIO(got["S0", "merge"][1][0]), sep="\t", index_col=0)
    assert set(matrix["hgmd_rs"]) <= {0.0, 0.5, 1e-05, 0.25, 3.0, 1e22, 7.0}
    assert len(set(matrix["hgmd_rs"])) > 2


def test_join_with_no_variants_matches_baseline(old, new, tmp_path):
    rng = np.random.RandomState(3)
    by_chr = {1: _scores_table(rng, 1, 4, [])}
    tables = _expansion_tables(rng, by_chr, [])
    references = _write_references(tmp_path, rng, tables, STATS_COLS)
    scores, _, phrank, _ = _write_sample_inputs(tmp_path, rng, "S0", by_chr, "full")
    pd.read_csv(scores[0]).iloc[:0].to_csv(scores[0], index=False)  # header only
    results = {}
    for tag, mod in [("old", old), ("new", new)]:
        mod.join._init_join_phrank_worker(references, REF_VER)
        results[tag] = _outcome(
            lambda mod=mod, tag=tag: _read(
                mod.join._join_phrank_worker_run(
                    scores[0], phrank, "S0", tmp_path / tag, references, REF_VER, True
                )
            )
        )
    assert results["new"] == results["old"]


def test_join_phrank_strips_transcript_and_intergenic_suffixes(new, tmp_path):
    """Requirement, not baseline: varId loses everything from the first `_E` and then `_-`."""
    rng = np.random.RandomState(1)
    by_chr = {1: _scores_table(rng, 1, 6, [])}
    by_chr[1]["varId"] = [
        "1_150_A_G_ENST00000001",
        "1_150_A_G_-",
        "1_160_C_T",
        "1_170_G_A_ENST00000002",
        "1_180_T_C_-",
        "1_190_A_C",
    ]
    tables = _expansion_tables(rng, by_chr, [])
    references = _write_references(tmp_path, rng, tables, STATS_COLS)
    scores, _, phrank, _ = _write_sample_inputs(tmp_path, rng, "S0", by_chr, "full")
    new.join._init_join_phrank_worker(references, REF_VER)
    out = new.join._join_phrank_worker_run(
        scores[0], phrank, "S0", tmp_path / "w", references, REF_VER, True
    )
    joined = pd.read_csv(out, sep="\t", index_col=0)
    assert set(joined["varId"]) == {
        "1_150_A_G",
        "1_160_C_T",
        "1_170_G_A",
        "1_180_T_C",
        "1_190_A_C",
    }
