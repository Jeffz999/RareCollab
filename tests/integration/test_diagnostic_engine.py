"""
Long-span integration: feature table -> DiagnosticEngine.MoE -> Candidates.

Everything runs for real on CPU: the real DomainMoE class, a real checkpoint
read by torch.load, the real DataLoader, pyranges, pandas and feather I/O.
Nothing is stubbed.

The checkpoint's weights are designed, not trained, so every expected number
below follows from the weights by arithmetic:

    domain_logit_k = sum_j w_kj * z_kj          z = (feature - median) / std
    overall_logit  = sum_k a_k * domain_logit_k

with a_k the fusion weight of expert k (see FUSION_WEIGHT).  Each expert and
the fusion MLP are plain pass-throughs of that sum (offset in, offset out, no
LayerNorm, ReLU never clips), so a test can say what a variant must score
before running anything.
"""

import hashlib
import itertools
import multiprocessing
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from RareCollab import DiagnosticEngine as DE

# --------------------------------------------------------------------------
# Designed model
# --------------------------------------------------------------------------

DOMAINS = ["Database", "Genetics", "InSilico", "Overview", "Phenotype"]
FUSION_WEIGHT = {
    "Database": 1.0,
    "Genetics": 1.0,
    "InSilico": 2.0,
    "Overview": 0.5,
    "Phenotype": 1.5,
}

# domain -> list of (column, median, std, expert weight on the z-scored column)
FEATURES = {
    "Database": [("db_score", 0.5, 2.0, 1.0)],
    "Genetics": [("gen_burden", 0.0, 1.0, 1.0), ("gen_af", 0.1, 0.5, -1.0)],
    "InSilico": [("ins_cadd", 10.0, 4.0, 1.0)],
    "Overview": [("ov_score", 0.0, 1.0, 1.0)],
    "Phenotype": [("ph_score", -1.0, 2.0, 1.0)],
}
EXPERT_OFFSET = 100.0
FUSION_OFFSET = 1000.0
EMBED = 2
HIDDEN = [3]

SAMPLE_ID = "SYN001"
NBG = 130  # background variants, one gene each, descending score


def _build_checkpoint(path: Path) -> None:
    """Save a checkpoint in the layout MoE() loads, with designed weights."""
    domain_input = {d: len(FEATURES[d]) for d in DOMAINS}
    model = DE.DomainMoE(
        domain_input=domain_input,
        fusion_hidden_dims=HIDDEN,
        expert_embed_dim=EMBED,
        use_layer_norm=False,
        expert_dropout=0.2,
        fusion_dropout=0.2,
    )
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        for k, d in enumerate(DOMAINS):
            ex = model.experts[d]
            for j, (_, _, _, w) in enumerate(FEATURES[d]):
                ex.net[0].weight[0, j] = w
            ex.net[0].bias[0] = EXPERT_OFFSET
            ex.net[3].weight[0, 0] = 1.0
            ex.head.weight[0, 0] = 1.0
            ex.head.bias[0] = -EXPERT_OFFSET
            model.fusion.mlp[0].weight[0, k * EMBED] = FUSION_WEIGHT[d]
        model.fusion.mlp[0].bias[0] = FUSION_OFFSET - EXPERT_OFFSET * sum(FUSION_WEIGHT.values())
        model.fusion.out.weight[0, 0] = 1.0
        model.fusion.out.bias[0] = -FUSION_OFFSET

    preprocs = {
        d: {
            "out_dim": len(FEATURES[d]),
            "fitted": [
                {"name": c, "kind": "num", "median": med, "std": std, "categories": []}
                for c, med, std, _ in FEATURES[d]
            ],
        }
        for d in DOMAINS
    }
    torch.save(
        {
            "state_dict": model.state_dict(),
            "domain_names": DOMAINS,
            "domain_preprocs_state": preprocs,
            "fusion_hidden_dims": HIDDEN,
            "expert_embed_dim": EMBED,
            "use_layer_norm": False,
            "expert_dropout": 0.2,
            "fusion_dropout": 0.2,
        },
        path,
    )


# --------------------------------------------------------------------------
# Designed variants
# --------------------------------------------------------------------------


@dataclass
class V:
    """One synthetic variant, described by the z-scores the model will see."""

    name: str
    gene: str
    varid: str
    z: dict  # domain -> z; Genetics may be a (burden_z, af_z) pair; None = NaN feature
    dominant: int = 0
    recessive: int = 0
    zyg: float = 1.0
    extra_genes: list = field(default_factory=list)  # [(gene, z)] second-transcript rows


def _all(z: float) -> dict:
    return {d: z for d in DOMAINS}


_JITTER = itertools.count(1)


def _only(base: float, **over) -> dict:
    """`base` in every expert, except `over`. Each base gets a private nudge so no two
    variants tie in any expert (ties would make the expected ranks float-noise)."""
    z = {d: base + 0.00073 * next(_JITTER) for d in DOMAINS}
    return {**z, **over}


def _logit(z: dict) -> float:
    total = 0.0
    for d in DOMAINS:
        zd = z[d]
        if d == "Genetics":
            zd = zd if isinstance(zd, tuple) else (zd, 0.0)
            zd = zd[0] - zd[1]
        total += FUSION_WEIGHT[d] * (0.0 if zd is None else zd)
    return total


# Backgrounds: all experts agree, scores fall 0.02 z per step from 0.99, so overall logit
# is 5.94 - 0.12*i (6 = sum of fusion weights).
def _background() -> list[V]:
    out = []
    for i in range(NBG):
        out.append(
            V(
                f"BG{i:03d}",
                f"BGGENE{i:03d}",
                f"{1 + i % 20}_{100_000 + 137 * i}_A_G",
                _all(0.99 - 0.02 * i),
            )
        )
    return out


def _specials() -> list[V]:
    global _JITTER
    _JITTER = itertools.count(1)  # same nudges on every call
    return [
        # Looks pathogenic in every expert.
        V("PATHO", "PATHGENE", "1_1000100_G_A", _all(3.0), dominant=1),
        # Looks benign in every expert, with a common allele on the Genetics AF feature.
        V(
            "BENIGN",
            "BENIGNGENE",
            "2_2000200_C_T",
            {
                "Database": -2.0,
                "Genetics": (-1.0, 1.0),
                "InSilico": -2.0,
                "Overview": -2.0,
                "Phenotype": -2.0,
            },
        ),
        # Single-expert strength, 10th in that expert (the cut-off edge), middling overall.
        V("INSIL", "INSILGENE", "3_3000300_A_C", _only(-0.5, InSilico=0.98)),
        V("INSIL11", "INSIL11GENE", "3_3000999_A_C", _only(-0.5, InSilico=0.975)),
        V("DBASE", "DBGENE", "4_4000400_A_C", _only(-0.53, Database=0.96)),
        V("GENET", "GENGENE", "5_5000500_A_C", _only(-0.5, Genetics=0.955)),
        # Same raw strength in a low-weight expert only: must not outrank a modest InSilico hit.
        V("DECOYOV", "DECOYOVGENE", "6_6000600_A_C", _only(0.0, Overview=4.0)),
        V("DECOYIN", "DECOYINGENE", "7_7000700_A_C", _only(0.0, InSilico=1.45)),
        # RNA evidence, mid-table.
        V("SPLSIG", "SPLGENE", "8_8000800_A_C", _all(-0.207)),
        V("SPLWEAK", "SPLWEAKGENE", "9_9000900_A_C", _all(-0.223)),
        V("SPLFAR", "SPLFARGENE", "10_1000100_A_C", _all(-1.507)),
        V("OUTSIG", "OUTGENE", "11_1100110_A_C", _all(-0.263)),
        V("OUTWEAK", "OUTWEAKGENE", "12_1200120_A_C", _all(-0.307)),
        # Recessive gene: strong hit + weak partner; and a weak-only recessive gene.
        V("CH1", "CHGENE", "13_1300130_A_C", _all(1.5), recessive=1, zyg=1.0),
        V("CH2", "CHGENE", "13_1300999_G_T", _all(-1.6), recessive=1, zyg=1.0),
        V("RECWEAK1", "RECWEAKGENE", "14_1400140_A_C", _all(-1.553), recessive=1),
        V("RECWEAK2", "RECWEAKGENE", "14_1400999_A_C", _all(-1.653), recessive=1),
        # Dominant gene: strong hit + weak partner; partner is not rescued.
        V("DOM1", "DOMGENE", "15_1500150_A_C", _all(1.4), dominant=1),
        V("DOM2", "DOMGENE", "15_1500999_A_C", _all(-1.7), dominant=1),
        # Placeholder gene, off-genome contig, X-linked, two-gene variant, NaN feature.
        V("DASH", "-", "16_1600160_A_C", _all(1.3)),
        V("MITO", "MTGENE", "M_1500_A_G", _all(1.25)),
        V("XLINK", "XGENE", "23_154000000_C_T", _all(1.2)),
        V("MULTI", "MULTIA", "17_1700170_A_C", _all(1.1), extra_genes=[("MULTIB", _all(-1.8))]),
        V("NANV", "NANGENE", "18_1800180_A_C", _only(-0.4, Database=None)),
        # Junction-boundary probes: all near z=0, i.e. around overall rank 60 (inside 21..100).
        V("JEND_IN", "BGGENE_JEI", "1_6000000_A_G", _all(0.0123)),
        V("JEND_OUT", "BGGENE_JEO", "2_6000000_A_G", _all(0.0247)),
        V("JSTART_OUT", "BGGENE_JSO", "3_6000000_A_G", _all(0.0371)),
        V("JSTART_IN", "BGGENE_JSI", "4_6000000_A_G", _all(0.0453)),
        V("JCHR_OUT", "BGGENE_JCO", "5_6000000_A_G", _all(0.0617)),
    ]


def _variants() -> list[V]:
    return _background() + _specials()


def _feature_value(domain: str, col_idx: int, z) -> float:
    _, med, std, _ = FEATURES[domain][col_idx]
    return np.nan if z is None else med + std * z


def _feature_table(variants: list[V], sample_id: str) -> pd.DataFrame:
    """The layout GenerateFeatures' VarToGene writes: <sample>.vartogene.feather."""
    rows = []
    for v in variants:
        for gene, z in [(v.gene, v.z)] + [(g, zz) for g, zz in v.extra_genes]:
            row = {
                "varId": v.varid,
                "dominant": v.dominant,
                "recessive": v.recessive,
                "zyg": v.zyg,
                "cons_frameshift_variant": 0,
                "gnomadGenePLI": 0.5,
                "gnomadGeneOELof": 0.5,
                "gnomadGeneOELofUpper": 0.7,
                "unused_noise_feature": 123.0,  # in no expert: must be ignored
            }
            for d in DOMAINS:
                zd = z[d]
                if d == "Genetics":
                    zb, za = zd if isinstance(zd, tuple) else (zd, 0.0)
                    row["gen_burden"] = _feature_value(d, 0, zb)
                    row["gen_af"] = _feature_value(d, 1, za)
                else:
                    row[FEATURES[d][0][0]] = _feature_value(d, 0, zd)
            tx = f"ENST{len(rows):011d}"
            row.update(
                {
                    "geneSymbol": gene,
                    "HGVSc": f"{tx}.1:c.{len(rows) + 1}A>G",
                    "HGVSp": f"{tx}.1:p.Lys{len(rows) + 1}Arg",
                    "transcript_id": tx,
                    "HGVSc_core": f"c.{len(rows) + 1}A>G",
                    "transcript_score": 7,
                    "is_causal": 0,
                    "identifier": sample_id,
                }
            )
            rows.append(row)
    df = pd.DataFrame(rows)
    df["zyg"] = df["zyg"].astype("float64")
    return df


def _expected_logit(v: V, gene_z=None) -> float:
    return _logit(v.z if gene_z is None else gene_z)


def _reference(variants: list[V]) -> pd.DataFrame:
    """Per-variant expected overall logit and ranks, from the weights alone."""
    rows = []
    for v in variants:
        zs = [v.z] + [z for _, z in v.extra_genes]
        rec = {"name": v.name, "varId": v.varid, "logit": max(_logit(z) for z in zs)}
        for d in DOMAINS:
            vals = []
            for z in zs:
                zd = z[d]
                if d == "Genetics":
                    zd = zd if isinstance(zd, tuple) else (zd, 0.0)
                    zd = zd[0] - zd[1]
                vals.append(0.0 if zd is None else zd)
            rec[d] = max(vals)
        rows.append(rec)
    ref = pd.DataFrame(rows)

    def rank(col):
        gaps = np.diff(np.sort(ref[col].to_numpy()))
        assert gaps.min() > 5e-4, f"design has a near-tie in {col}"
        return ref[col].map(lambda x: 1 + int((ref[col] > x).sum()))

    ref["rank"] = rank("logit")
    for d in DOMAINS:
        ref[f"rank_{d}"] = rank(d)
    return ref


# --------------------------------------------------------------------------
# RNA tables, in the layout PrepareRNAEvidence writes
# --------------------------------------------------------------------------


def _pos(varid: str) -> int:
    return int(varid.split("_")[1])


def _chr(varid: str) -> str:
    c = varid.split("_")[0]
    return "chr" + {"23": "X", "24": "Y"}.get(c, c)


def _junction(sid, chrom, start, end, gene, p, strand="+"):
    return {
        "sampleID": sid,
        "seqnames": chrom,
        "start": start,
        "end": end,
        "strand": strand,
        "hgnc_symbol": gene,
        "pvaluesBetaBinomial_jaccard": p,
        "psi5": 0.1,
        "psi3": 0.2,
        "rawOtherCounts_psi5": 11,
        "rawOtherCounts_psi3": 12,
        "rawCountsJnonsplit": 13,
        "jaccard": 0.3,
        "rawOtherCounts_jaccard": 14,
        "delta_jaccard": -0.4,
        "delta_psi5": -0.05,
        "delta_psi3": -0.06,
        "predictedMeans_jaccard": 0.7,
    }


def _splicing_table(sid: str, vars_by_name: dict, edge: tuple) -> pd.DataFrame:
    def pos(n):
        return _pos(vars_by_name[n].varid)

    def chrom(n):
        return _chr(vars_by_name[n].varid)

    j = []
    # SPLSIG: two junctions overlap; the smaller p-value wins, and its start is reported.
    p = pos("SPLSIG")
    j.append(_junction(sid, chrom("SPLSIG"), p - 500, p + 500, "SPLGENE", 0.3))
    j.append(_junction(sid, chrom("SPLSIG"), p - 100, p + 100, "SPLGENE;SPLNEIGHBOUR", 1e-7))
    # A second junction of SPLGENE far from any variant, to prove the gene p is a min.
    j.append(_junction(sid, "chr20", 70_000_000, 70_000_900, "SPLGENE", 1e-3))
    p = pos("SPLWEAK")
    j.append(_junction(sid, chrom("SPLWEAK"), p - 50, p + 50, "SPLWEAKGENE", 1e-3))
    p = pos("SPLFAR")
    j.append(_junction(sid, chrom("SPLFAR"), p - 50, p + 50, "SPLFARGENE", 1e-9))
    # Inclusive-end / start boundary probes.
    p = pos("JEND_IN")
    j.append(_junction(sid, chrom("JEND_IN"), p - 200, p, "BGGENE_JEI", 1e-9))
    p = pos("JEND_OUT")
    j.append(_junction(sid, chrom("JEND_OUT"), p - 200, p - 1, "BGGENE_JEO", 1e-9))
    p = pos("JSTART_OUT")
    j.append(_junction(sid, chrom("JSTART_OUT"), p + 1, p + 200, "BGGENE_JSO", 1e-9))
    p = pos("JSTART_IN")
    j.append(_junction(sid, chrom("JSTART_IN"), p, p + 200, "BGGENE_JSI", 1e-9))
    p = pos("JCHR_OUT")
    j.append(_junction(sid, "chr21", p - 100, p + 100, "BGGENE_JCO", 1e-9))
    # Two plain background variants, 100th and 101st overall, with equally strong junctions.
    for n in edge:
        p = pos(n)
        j.append(_junction(sid, chrom(n), p - 50, p + 50, vars_by_name[n].gene, 1e-9))
    return pd.DataFrame(j)


def _expression_table(sid: str) -> pd.DataFrame:
    rows = [
        ("OUTGENE", 1e-8, 1e-6, -4.2, -1.5, 3, -3.9),
        ("OUTWEAKGENE", 0.2, 0.9, -0.8, -0.1, 90, -0.7),
        ("ELSEWHERE", 1e-9, 1e-7, 5.0, 2.0, 5000, 4.8),  # gene no variant sits in
    ]
    return pd.DataFrame(
        {
            "sampleID": sid,
            "GeneSymbol": [r[0] for r in rows],
            "pValue": [r[1] for r in rows],
            "padjust": [r[2] for r in rows],
            "zScore": [r[3] for r in rows],
            "l2fc": [r[4] for r in rows],
            "rawcounts": [r[5] for r in rows],
            "RawZscore": [r[6] for r in rows],
        }
    )


def _ase_table(sid: str, vars_by_name: dict) -> pd.DataFrame:
    def row(name, ref_c, alt_c, pval, mae):
        v = vars_by_name[name]
        chrom, pos, ref, alt = v.varid.split("_")
        tot = ref_c + alt_c
        return {
            "sampleID": sid,
            "varId": v.varid,
            "CHROM": chrom,
            "POS": int(pos),
            "REF": ref,
            "ALT": alt,
            "REF_COUNT": ref_c,
            "ALT_COUNT": alt_c,
            "TOTAL_COUNT": tot,
            "ALT_RATIO": alt_c / tot,
            "PVAL": pval,
            "QVAL": min(1.0, pval * 3),
            "IS_MAE": mae,
        }

    return pd.DataFrame(
        [row("PATHO", 5, 95, 1e-20, 1), row("BG003", 50, 50, 0.9, 0), row("CH1", 20, 60, 1e-6, 1)]
    )


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------


@pytest.fixture(scope="module", autouse=True)
def _force_cpu():
    """MoE picks CUDA when present: pin the CPU fallback so values are device-independent."""
    mp = pytest.MonkeyPatch()
    mp.setattr(torch.cuda, "is_available", lambda: False)
    yield
    mp.undo()


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """Inputs on disk: reference bundle stand-in, feature tables, RNA tables."""
    root = tmp_path_factory.mktemp("diag")
    model = root / "MoE_finalized.pt"
    _build_checkpoint(model)
    refs = SimpleNamespace(rarecollab=SimpleNamespace(moe_model=model))

    variants = _variants()
    by_name = {v.name: v for v in variants}
    feats = root / "features"
    feats.mkdir()
    full = feats / f"{SAMPLE_ID}.vartogene.feather"
    _feature_table(variants, SAMPLE_ID).to_feather(full)

    small_names = ["PATHO", "BENIGN", "BG000", "BG001", "INSIL"]
    small_vars = [by_name[n] for n in small_names]
    small = feats / "SMALL.vartogene.feather"
    _feature_table(small_vars, "SMALL").to_feather(small)

    rna = root / "rna"
    rna.mkdir()
    ref = _reference(variants)
    plain = ref[ref["name"].str.startswith("BG")].set_index("rank")["name"]
    edge = (plain[100], plain[101])
    splicing = rna / "splicing.feather"
    _splicing_table(SAMPLE_ID, by_name, edge).to_feather(splicing)
    expression = rna / "expression.feather"
    _expression_table(SAMPLE_ID).to_feather(expression)
    ase = rna / "ase.feather"
    _ase_table(SAMPLE_ID, by_name).to_feather(ase)

    return SimpleNamespace(
        root=root,
        refs=refs,
        variants=variants,
        by_name=by_name,
        full=full,
        small=small,
        small_vars=small_vars,
        splicing=splicing,
        expression=expression,
        ase=ase,
        ref=ref,
        edge=edge,
        small_ref=_reference(small_vars),
    )


def _sheet(world):
    rows = [
        {"sampleID": SAMPLE_ID, "vartogene_feather_path": str(world.full)},
        {"sampleID": "SMALL", "vartogene_feather_path": str(world.small)},
        {"sampleID": "GONE", "vartogene_feather_path": str(world.root / "features/nope.feather")},
    ]
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def moe_run(world, tmp_path_factory):
    work = tmp_path_factory.mktemp("work_a")
    sheet = DE.MoE(_sheet(world), work, references=world.refs)
    scores = {
        s: pd.read_feather(p)
        for s, p in zip(sheet.sampleID, sheet.moe_score_path)
        if isinstance(p, str)
    }
    return SimpleNamespace(work=work, sheet=sheet, scores=scores)


def _by_name(world, df):
    names = {v.varid: v.name for v in world.variants}
    out = df.copy()
    out["name"] = out["varId"].map(names)
    return out


# --------------------------------------------------------------------------
# MoE
# --------------------------------------------------------------------------

MOE_COLUMNS = [
    "varId", "identifier", "geneSymbol", "dominant", "recessive", "zyg", "HGVSc",
    "cons_frameshift_variant", "transcript_id", "HGVSc_core", "HGVSp", "transcript_score",
    "gnomadGenePLI", "gnomadGeneOELof", "gnomadGeneOELofUpper", "is_causal",
    "overall_logit", "overall_prob",
]  # fmt: skip


def test_cpu_fallback_is_what_runs():
    """No CUDA here (and pinned off by the module fixture): every test below ran on CPU."""
    assert not torch.cuda.is_available()


def test_moe_output_schema_rows_and_samplesheet(world, moe_run):
    out = moe_run.scores[SAMPLE_ID]
    n_in = len(pd.read_feather(world.full))
    assert len(out) == n_in
    expected_cols = MOE_COLUMNS + [f"{p}_{d}" for d in DOMAINS for p in ("score", "rank")]
    expected_cols.append("Diagnostic_Engine_Rank")
    assert set(out.columns) == set(expected_cols)
    assert "unused_noise_feature" not in out.columns
    # Row order and identity preserved.
    pd.testing.assert_series_equal(out["varId"], pd.read_feather(world.full)["varId"])

    sheet = moe_run.sheet
    assert list(sheet.sampleID) == [SAMPLE_ID, "SMALL", "GONE"]
    out_dir = moe_run.work / "Diagnostic_results" / "DNA_MoE"
    assert Path(sheet.moe_score_path[0]) == out_dir / f"{SAMPLE_ID}_MoE_scores.feather"
    # A sample whose feature file is missing is skipped, not fatal, and has no path.
    assert pd.isna(sheet.moe_score_path[2])
    assert not (out_dir / "GONE_MoE_scores.feather").exists()
    # The sheet on disk is the same sheet the caller gets back.
    on_disk = pd.read_csv(moe_run.work / "samplesheet_with_paths.csv")
    assert list(on_disk.moe_score_path.dropna()) == list(sheet.moe_score_path.dropna())
    # No temp files left behind by the atomic write.
    assert not list(out_dir.glob(".*tmp"))


def test_moe_scores_follow_the_designed_weights(world, moe_run):
    out = _by_name(world, moe_run.scores[SAMPLE_ID])
    ref = world.ref.set_index("varId")
    # One row per variant is unambiguous; MULTI has two rows with different scores.
    single = out[~out["varId"].isin(["17_1700170_A_C"])]
    exp = single["varId"].map(ref["logit"]).to_numpy()
    np.testing.assert_allclose(single["overall_logit"].to_numpy(), exp, atol=2e-3)
    np.testing.assert_allclose(single["overall_prob"].to_numpy(), 1 / (1 + np.exp(-exp)), atol=1e-4)
    for d in DOMAINS:
        np.testing.assert_allclose(
            single[f"score_{d}"].to_numpy(), single["varId"].map(ref[d]).to_numpy(), atol=2e-3
        )


def test_moe_scores_are_finite_and_probabilities_in_range(moe_run):
    for df in moe_run.scores.values():
        num = df[["overall_logit", "overall_prob"] + [f"score_{d}" for d in DOMAINS]]
        assert np.isfinite(num.to_numpy()).all()
        assert df["overall_prob"].between(0.0, 1.0).all()
        # prob is a monotone function of the logit: order must agree.
        order = df.sort_values("overall_logit")["overall_prob"].to_numpy()
        assert (np.diff(order) >= 0).all()


def test_moe_pathogenic_outranks_benign(moe_run):
    out = moe_run.scores[SAMPLE_ID].set_index("varId")
    patho, benign = out.loc["1_1000100_G_A"], out.loc["2_2000200_C_T"]
    assert patho["overall_logit"] > benign["overall_logit"]
    assert patho["overall_prob"] > 0.999 and benign["overall_prob"] < 0.001
    assert patho["Diagnostic_Engine_Rank"] == 1
    assert benign["Diagnostic_Engine_Rank"] == out["Diagnostic_Engine_Rank"].max()
    for d in DOMAINS:
        # DECOYOV is built to beat PATHO on the Overview expert alone.
        assert patho[f"rank_{d}"] == (2 if d == "Overview" else 1)
        assert benign[f"rank_{d}"] == out[f"rank_{d}"].max()


def test_moe_ranks_match_expected_order(world, moe_run):
    out = moe_run.scores[SAMPLE_ID]
    ref = world.ref.set_index("varId")
    r = out.groupby("varId")["Diagnostic_Engine_Rank"].first()
    assert (r == ref["rank"].reindex(r.index)).all()
    for d in DOMAINS:
        rd = out.groupby("varId")[f"rank_{d}"].first()
        assert (rd == ref[f"rank_{d}"].reindex(rd.index)).all()
    # Ranks are dense 1..n over the distinct variants (the design has no ties).
    assert sorted(r.unique()) == list(range(1, r.nunique() + 1))


def test_moe_weights_not_raw_feature_size_decide_rank(world, moe_run):
    out = _by_name(world, moe_run.scores[SAMPLE_ID]).set_index("name")
    # DECOYOV has the larger raw feature (z=4 vs 1.45) but sits on the 0.5-weight expert.
    assert out.loc["DECOYIN", "overall_logit"] > out.loc["DECOYOV", "overall_logit"]
    assert (
        out.loc["DECOYIN", "Diagnostic_Engine_Rank"] < out.loc["DECOYOV", "Diagnostic_Engine_Rank"]
    )
    # ...while inside its own expert it is the strongest of all.
    assert out.loc["DECOYOV", "rank_Overview"] == 1


def test_moe_missing_feature_value_is_imputed_to_median(world, moe_run):
    out = _by_name(world, moe_run.scores[SAMPLE_ID]).set_index("name")
    # NaN Database feature -> z = 0 for that expert, not NaN poisoning the row.
    assert out.loc["NANV", "score_Database"] == pytest.approx(0.0, abs=2e-3)
    # The other four experts keep their designed scores, so the row is the sum of those alone.
    z = world.by_name["NANV"].z
    expected = sum(FUSION_WEIGHT[d] * z[d] for d in DOMAINS if d != "Database")
    assert out.loc["NANV", "overall_logit"] == pytest.approx(expected, abs=2e-3)


def test_moe_rank_is_per_variant_and_shared_across_gene_rows(world, moe_run):
    out = _by_name(world, moe_run.scores[SAMPLE_ID])
    multi = out[out["name"] == "MULTI"].sort_values("geneSymbol")
    assert list(multi.geneSymbol) == ["MULTIA", "MULTIB"]
    # Row scores differ per gene row...
    assert multi.overall_logit.iloc[0] == pytest.approx(6 * 1.1, abs=2e-3)
    assert multi.overall_logit.iloc[1] == pytest.approx(6 * -1.8, abs=2e-3)
    # ...but the rank is the variant's, taken from its best row.
    assert multi.Diagnostic_Engine_Rank.nunique() == 1
    best_ref = int(world.ref.set_index("name").loc["MULTI", "rank"])
    assert multi.Diagnostic_Engine_Rank.iloc[0] == best_ref


def test_moe_ranks_on_logit_by_default_where_probability_saturates(world, tmp_path):
    # logits 18 and 21: both round to probability 1.0 in float32, so only the logit separates them.
    hi = V("HI", "HIGENE", "1_100_A_G", _all(3.5))
    lo = V("LO", "LOGENE", "2_200_A_G", _all(3.0))
    path = tmp_path / "sat.feather"
    _feature_table([lo, hi], "SAT").to_feather(path)
    sheet = pd.DataFrame({"sampleID": ["SAT"], "vartogene_feather_path": [str(path)]})
    on_logit = DE.MoE(sheet, tmp_path / "a", references=world.refs)
    on_prob = DE.MoE(sheet, tmp_path / "b", references=world.refs, RANK_ON_LOGIT=False)
    a = pd.read_feather(on_logit.moe_score_path[0]).set_index("geneSymbol")
    b = pd.read_feather(on_prob.moe_score_path[0]).set_index("geneSymbol")
    assert a.loc["HIGENE", "overall_logit"] == pytest.approx(21.0, abs=2e-3)
    assert a.loc["HIGENE", "Diagnostic_Engine_Rank"] == 1
    assert a.loc["LOGENE", "Diagnostic_Engine_Rank"] == 2
    # Ranking on probability can never put the weaker variant first.
    assert b.loc["HIGENE", "Diagnostic_Engine_Rank"] <= b.loc["LOGENE", "Diagnostic_Engine_Rank"]


def test_moe_rank_on_prob_agrees_with_logit_when_probabilities_are_distinct(world, tmp_path):
    sheet = _sheet(world).iloc[1:2]  # SMALL: logits well inside the sigmoid's resolving range
    s1 = DE.MoE(sheet, tmp_path / "w1", references=world.refs)
    s2 = DE.MoE(sheet, tmp_path / "w2", references=world.refs, RANK_ON_LOGIT=False)
    a = pd.read_feather(s1.moe_score_path.iloc[0])
    b = pd.read_feather(s2.moe_score_path.iloc[0])
    big = a["overall_logit"].abs() < 15
    assert list(a.loc[big, "Diagnostic_Engine_Rank"].rank()) == list(
        b.loc[big, "Diagnostic_Engine_Rank"].rank()
    )


def test_moe_small_sample_ranks_are_within_the_sample(world, moe_run):
    out = moe_run.scores["SMALL"].set_index("varId")
    ref = world.small_ref.set_index("varId")
    assert len(out) == len(world.small_vars)
    assert (out["Diagnostic_Engine_Rank"] == ref["rank"].reindex(out.index)).all()
    assert out.loc["1_1000100_G_A", "Diagnostic_Engine_Rank"] == 1
    assert out.loc["2_2000200_C_T", "Diagnostic_Engine_Rank"] == len(world.small_vars)
    assert (out["identifier"] == "SMALL").all()


def test_moe_run_twice_gives_identical_results(world, moe_run, tmp_path):
    again = DE.MoE(_sheet(world), tmp_path / "w", references=world.refs)
    for sid, first in moe_run.scores.items():
        p = again.loc[again.sampleID == sid, "moe_score_path"].iloc[0]
        pd.testing.assert_frame_equal(pd.read_feather(p), first, check_exact=True)


def test_moe_overwrite_false_reuses_and_overwrite_true_rebuilds(world, tmp_path):
    work = tmp_path / "w"
    feats = tmp_path / "f"
    feats.mkdir()
    path = feats / "S.vartogene.feather"
    table = _feature_table(world.small_vars, "S")
    table.to_feather(path)
    sheet = pd.DataFrame({"sampleID": ["S"], "vartogene_feather_path": [str(path)]})

    first = DE.MoE(sheet, work, references=world.refs)
    out_path = Path(first.moe_score_path[0])
    before = out_path.read_bytes()
    before_df = pd.read_feather(out_path).set_index("varId")
    assert before_df.loc["1_1000100_G_A", "Diagnostic_Engine_Rank"] == 1

    # Input changes under a finished output: the PATHO variant becomes benign-looking.
    changed = table.copy()
    patho = changed["varId"] == "1_1000100_G_A"
    for d in DOMAINS:
        col, med, std, _ = FEATURES[d][0]
        changed.loc[patho, col] = med + std * -3.0
    changed.to_feather(path)

    reused = DE.MoE(sheet, work, references=world.refs)  # overwrite=False
    assert reused.moe_score_path[0] == first.moe_score_path[0]
    assert out_path.read_bytes() == before

    # Reuse does not need the input at all.
    path.rename(feats / "moved.feather")
    again = DE.MoE(sheet, work, references=world.refs)
    assert again.moe_score_path[0] == first.moe_score_path[0]
    assert out_path.read_bytes() == before
    (feats / "moved.feather").rename(path)

    rebuilt = DE.MoE(sheet, work, references=world.refs, overwrite=True)
    assert rebuilt.moe_score_path[0] == first.moe_score_path[0]
    after = pd.read_feather(out_path).set_index("varId")
    assert after.loc["1_1000100_G_A", "Diagnostic_Engine_Rank"] == len(world.small_vars)
    assert after.loc["1_1000100_G_A", "overall_logit"] == pytest.approx(-18.0, abs=2e-3)


def test_moe_runs_under_the_default_start_method(world, tmp_path):
    """Python 3.14 defaults to forkserver; MoE must not need anything unpicklable."""
    previous = multiprocessing.get_start_method()
    multiprocessing.set_start_method("forkserver", force=True)
    try:
        res = DE.MoE(_sheet(world).iloc[:2], tmp_path, references=world.refs)
    finally:
        multiprocessing.set_start_method(previous, force=True)
    assert res.moe_score_path.notna().all()


def test_moe_requires_feature_path_column(world, tmp_path):
    with pytest.raises(ValueError):
        DE.MoE(pd.DataFrame({"sampleID": ["a"]}), tmp_path, references=world.refs)


def test_moe_rejects_checkpoint_that_does_not_match_its_weights(world, tmp_path):
    bad = tmp_path / "bad.pt"
    ckpt = torch.load(world.refs.rarecollab.moe_model, map_location="cpu", weights_only=False)
    ckpt["expert_embed_dim"] = EMBED + 1  # weights no longer fit the declared shape
    torch.save(ckpt, bad)
    refs = SimpleNamespace(rarecollab=SimpleNamespace(moe_model=bad))
    with pytest.raises(RuntimeError):
        DE.MoE(_sheet(world).iloc[:1], tmp_path / "w", references=refs)


# --------------------------------------------------------------------------
# Candidates: DNA only
# --------------------------------------------------------------------------


def _rules_split(cell: str) -> set[str]:
    return set(cell.split(", ")) if cell else set()


@pytest.fixture(scope="module")
def dna_cands(world, moe_run):
    sheet = moe_run.sheet.iloc[:2].copy()  # SYN001 and SMALL, both with MoE output
    res = DE.Candidates(sheet, moe_run.work)
    cands = pd.read_feather(res.candidates_path[0])
    return SimpleNamespace(sheet=res, cands=_by_name(world, cands), work=moe_run.work)


def test_candidates_dna_only_schema_and_paths(world, moe_run, dna_cands):
    res = dna_cands.sheet
    expected = moe_run.work / "Diagnostic_results" / "Candidates" / f"{SAMPLE_ID}_nomcand.feather"
    assert Path(res.candidates_path[0]) == expected and expected.exists()
    assert Path(res.candidates_path[1]).name == "SMALL_nomcand.feather"
    c = dna_cands.cands
    for col in ("evidence_rules", "is_compound_het_group", "Chromosome", "Pos"):
        assert col in c.columns
    # Coordinates helper columns used for the join are not leaked.
    assert "Start" not in c.columns and "End" not in c.columns
    # All MoE columns survive.
    for col in MOE_COLUMNS + ["Diagnostic_Engine_Rank"] + [f"rank_{d}" for d in DOMAINS]:
        assert col in c.columns
    # With no RNA given, all RNA columns exist but are empty.
    fraser = [col for col in c.columns if col.startswith("Fraser_")]
    assert len(fraser) == 15
    for col in fraser + ["Outrider_pValue", "Outrider_zScore", "ASE_PVAL", "ASE_ALT_RATIO"]:
        assert c[col].isna().all(), col
    assert not (c["evidence_rules"] == "").any()


def test_candidates_dna_only_selection(world, dna_cands):
    c = dna_cands.cands
    names = set(c["name"].dropna())
    ref = world.ref.set_index("name")

    # Rank <= 20 is always in, with the "Strong DNA Evidence" label.
    top20 = set(ref.index[ref["rank"] <= 20]) - {"DASH", "MITO"}
    assert top20 <= names
    for n in top20:
        assert "Strong DNA Evidence" in _rules_split(
            c.loc[c["name"] == n, "evidence_rules"].iloc[0]
        )
    # Rank 21 and worse needs a per-expert rule, or a recessive partner.
    deep = c[c["Diagnostic_Engine_Rank"] > 20]
    assert not deep.empty
    assert (deep["rank_InSilico"].le(10) | deep["rank_Database"].le(10) | deep["rank_Genetics"].le(10)
            | deep["recessive"].eq(1)).all()  # fmt: skip
    # Nothing past the top 100 enters on its own: only recessive-gene partners do.
    far = c[c["Diagnostic_Engine_Rank"] > 100]
    assert (far["recessive"] == 1).all()
    assert set(far["name"]) == {"CH2"}

    # The pathogenic variant is in; the benign one is not.
    assert "PATHO" in names and "BENIGN" not in names
    pr = _rules_split(c.loc[c["name"] == "PATHO", "evidence_rules"].iloc[0])
    assert pr == {
        "Strong DNA Evidence",
        "Strong In-Silico Evidence",
        "Strong Database Evidence",
        "Strong Genetics Evidence",
    }


def test_candidates_per_expert_rules_stop_at_rank_ten(world, dna_cands):
    c = dna_cands.cands.set_index("name")
    ref = world.ref.set_index("name")
    # Each of these is 10th in exactly one expert, and outside the overall top 20.
    for n, label, col in [
        ("INSIL", "Strong In-Silico Evidence", "rank_InSilico"),
        ("DBASE", "Strong Database Evidence", "rank_Database"),
        ("GENET", "Strong Genetics Evidence", "rank_Genetics"),
    ]:
        assert ref.loc[n, "rank"] > 20
        assert ref.loc[n, col] == 10
        assert c.loc[n, col] == 10
        assert _rules_split(c.loc[n, "evidence_rules"]) == {label}
    # DECOYOV is 2nd in the (non-rule) Overview expert and mid-table overall: not a candidate.
    assert "DECOYOV" not in c.index
    # DECOYIN is in-silico strong and below the top 20, picked for that reason.
    assert "Strong In-Silico Evidence" in _rules_split(c.loc["DECOYIN", "evidence_rules"])


def test_candidates_cutoffs_are_exact(world, dna_cands):
    c = dna_cands.cands.set_index("name")
    ref = world.ref.set_index("name")
    plain = ref[ref.index.str.startswith("BG")]
    # Overall rank 20 is in; the next plain background variant, rank 21+, is out.
    last_in = plain[plain["rank"] <= 20].sort_values("rank").iloc[-1]
    first_out = plain[plain["rank"] > 20].sort_values("rank").iloc[0]
    assert last_in["rank"] == 20 and first_out["rank"] == 21
    assert last_in.name in c.index and first_out.name not in c.index
    # 11th in the In-Silico expert (and 21..100 overall) is not enough on its own.
    assert ref.loc["INSIL11", "rank_InSilico"] == 11 and 20 < ref.loc["INSIL11", "rank"] <= 100
    assert "INSIL11" not in c.index


def test_candidates_evidence_labels_agree_with_the_ranks_they_report(dna_cands):
    c = dna_cands.cands
    for _, r in c.iterrows():
        rules = _rules_split(r["evidence_rules"])
        top100 = r["Diagnostic_Engine_Rank"] <= 100
        assert ("Strong DNA Evidence" in rules) == (r["Diagnostic_Engine_Rank"] <= 20)
        assert ("Strong In-Silico Evidence" in rules) == (top100 and r["rank_InSilico"] <= 10)
        assert ("Strong Database Evidence" in rules) == (top100 and r["rank_Database"] <= 10)
        assert ("Strong Genetics Evidence" in rules) == (top100 and r["rank_Genetics"] <= 10)
        assert "Strong RNA Evidence" not in rules  # no RNA given


def test_candidates_recessive_gene_pulls_in_weak_partner_only_with_strong_hit(dna_cands):
    c = dna_cands.cands.set_index("name")
    # CH1 strong + CH2 hopeless, same recessive gene: both are candidates.
    assert {"CH1", "CH2"} <= set(c.index)
    assert c.loc["CH2", "Diagnostic_Engine_Rank"] > 100
    assert _rules_split(c.loc["CH2", "evidence_rules"]) == {"Compound Heterozygous (Compound Het)"}
    assert "Compound Heterozygous (Compound Het)" in _rules_split(c.loc["CH1", "evidence_rules"])
    assert c.loc["CH1", "is_compound_het_group"] and c.loc["CH2", "is_compound_het_group"]
    # Recessive gene with only weak hits: neither is a candidate.
    assert not ({"RECWEAK1", "RECWEAK2"} & set(c.index))
    # Dominant gene: the weak partner is not rescued.
    assert "DOM1" in c.index and "DOM2" not in c.index


def test_candidates_drops_placeholder_gene_offgenome_contig_and_maps_x(dna_cands):
    c = dna_cands.cands.set_index("name")
    assert "DASH" not in c.index  # gene "-"
    assert "MITO" not in c.index  # contig outside chr1-22/X/Y
    assert c.loc["XLINK", "Chromosome"] == "chrX"
    assert c.loc["XLINK", "Pos"] == 154_000_000
    assert c.loc["PATHO", "Chromosome"] == "chr1" and c.loc["PATHO", "Pos"] == 1_000_100


def test_candidates_every_gene_row_of_a_strong_variant_is_kept(dna_cands):
    c = dna_cands.cands
    multi = c[c["name"] == "MULTI"]
    assert sorted(multi.geneSymbol) == ["MULTIA", "MULTIB"]


def test_candidates_small_sample_selection(dna_cands, world):
    sheet = dna_cands.sheet
    small = pd.read_feather(sheet.candidates_path[1])
    # 5 variants, all in the top 20 of their sample.
    assert len(small) == 5
    assert (small["identifier"] == "SMALL").all()


def test_candidates_run_twice_gives_identical_output(world, moe_run, dna_cands, tmp_path):
    # Fresh work dir with the same MoE files: no reuse can explain equality.
    sheet = moe_run.sheet.iloc[:2].copy()
    again = DE.Candidates(sheet, tmp_path, config={"candidates_workers": 3})
    for i in range(2):
        a = pd.read_feather(again.candidates_path[i])
        b = pd.read_feather(dna_cands.sheet.candidates_path[i])
        pd.testing.assert_frame_equal(a, b, check_exact=True)


def test_candidates_overwrite_false_reuses_existing_file(world, moe_run, tmp_path):
    sheet = moe_run.sheet.iloc[:2].copy()
    first = DE.Candidates(sheet, tmp_path)
    p = Path(first.candidates_path[0])
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    mtime = p.stat().st_mtime_ns

    # Corrupt the upstream scores: a recompute would now change or fail.
    moe_file = Path(sheet.moe_score_path[0])
    saved = moe_file.read_bytes()
    moe_file.write_bytes(b"not a feather file")
    try:
        reused = DE.Candidates(sheet, tmp_path)
        assert reused.candidates_path[0] == first.candidates_path[0]
        assert hashlib.sha256(p.read_bytes()).hexdigest() == digest
        assert p.stat().st_mtime_ns == mtime
        with pytest.raises(RuntimeError):
            DE.Candidates(sheet, tmp_path, overwrite=True)
    finally:
        moe_file.write_bytes(saved)

    rebuilt = DE.Candidates(sheet, tmp_path, overwrite=True)
    assert hashlib.sha256(Path(rebuilt.candidates_path[0]).read_bytes()).hexdigest() == digest


def test_candidates_overwrite_true_picks_up_new_scores(world, moe_run, tmp_path):
    sheet = moe_run.sheet.iloc[:2].copy()
    # Work on a copy of the MoE scores so the shared fixture's files stay intact.
    local = tmp_path / "moe_copy"
    local.mkdir()
    for i in range(2):
        src = Path(sheet.moe_score_path[i])
        dst = local / src.name
        dst.write_bytes(src.read_bytes())
        sheet.loc[i, "moe_score_path"] = str(dst)
    first = DE.Candidates(sheet, tmp_path / "w")
    c1 = pd.read_feather(first.candidates_path[0])
    assert "1_1000100_G_A" in set(c1["varId"])

    # Demote the pathogenic variant out of every rule.
    moe = pd.read_feather(sheet.moe_score_path[0])
    m = moe["varId"] == "1_1000100_G_A"
    moe.loc[m, ["Diagnostic_Engine_Rank"] + [f"rank_{d}" for d in DOMAINS]] = 5000
    moe.to_feather(sheet.moe_score_path[0])
    stale = DE.Candidates(sheet, tmp_path / "w")
    assert "1_1000100_G_A" in set(pd.read_feather(stale.candidates_path[0])["varId"])
    fresh = DE.Candidates(sheet, tmp_path / "w", overwrite=True)
    assert "1_1000100_G_A" not in set(pd.read_feather(fresh.candidates_path[0])["varId"])


def test_candidates_requires_moe_column(tmp_path):
    with pytest.raises(ValueError):
        DE.Candidates(pd.DataFrame({"sampleID": ["a"]}), tmp_path)


def test_candidates_failure_names_the_missing_input(world, moe_run, tmp_path):
    sheet = moe_run.sheet.iloc[:1].copy()
    sheet.loc[0, "moe_score_path"] = str(tmp_path / "no_such_scores.feather")
    with pytest.raises(RuntimeError):
        DE.Candidates(sheet, tmp_path / "w")


# --------------------------------------------------------------------------
# Candidates: with RNA (FRASER / OUTRIDER / ASE)
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def rna_cands(world, moe_run):
    sheet = moe_run.sheet.iloc[:1].copy()
    sheet["analysis_name"] = "withrna"
    sheet["rna_splicing_path"] = str(world.splicing)
    sheet["rna_expression_path"] = str(world.expression)
    sheet["rna_ase_path"] = str(world.ase)
    res = DE.Candidates(sheet, moe_run.work)
    cands = _by_name(world, pd.read_feather(res.candidates_path[0]))
    return SimpleNamespace(sheet=res, cands=cands)


def test_rna_lands_in_its_own_analysis_folder(moe_run, dna_cands, rna_cands):
    p = Path(rna_cands.sheet.candidates_path[0])
    assert p.parent == moe_run.work / "Diagnostic_results" / "Candidates" / "withrna"
    assert p.name == f"{SAMPLE_ID}_nomcand.feather"
    # The DNA-only list is still there, untouched.
    assert Path(dna_cands.sheet.candidates_path[0]).exists()
    assert Path(dna_cands.sheet.candidates_path[0]).parent != p.parent


def test_rna_evidence_adds_candidates_that_dna_alone_misses(dna_cands, rna_cands, world):
    dna = set(dna_cands.cands["name"].dropna())
    rna = rna_cands.cands.set_index("name")
    # Significant FRASER / OUTRIDER variants in the top 100: in, labelled as RNA evidence.
    for n in ("SPLSIG", "OUTSIG"):
        assert n not in dna
        assert _rules_split(rna.loc[n, "evidence_rules"]) == {"Strong RNA Evidence"}
    assert set(dna) <= set(rna.index)
    # RNA only ever adds: every added candidate is one of the designed RNA hits or probes.
    added = set(rna.index) - dna
    assert {"SPLSIG", "OUTSIG", "JEND_IN", "JSTART_IN", world.edge[0]} == added


def test_rna_cutoffs_p_value_and_rank_both_required(rna_cands, world):
    rna = rna_cands.cands.set_index("name")
    ref = world.ref.set_index("name")
    # p = 1e-3 is not below 1e-5; OUTRIDER p = 0.2 neither.
    assert "SPLWEAK" not in rna.index and "OUTWEAK" not in rna.index
    # p = 1e-9 but beyond the top 100: not a candidate on RNA alone.
    assert ref.loc["SPLFAR", "rank"] > 100
    assert "SPLFAR" not in rna.index
    # The line sits at 100: rank 100 with p = 1e-9 is in, rank 101 with the same p is out.
    at100, at101 = world.edge
    assert ref.loc[at100, "rank"] == 100 and ref.loc[at101, "rank"] == 101
    assert at100 in rna.index and at101 not in rna.index
    assert _rules_split(rna.loc[at100, "evidence_rules"]) == {"Strong RNA Evidence"}


def test_rna_columns_carry_the_matching_evidence(rna_cands):
    rna = rna_cands.cands.set_index("name")
    # Variant-level FRASER: the min-p overlapping junction, not the wide p=0.3 one.
    s = rna.loc["SPLSIG"]
    assert s["Fraser_pvaluesBetaBinomial_jaccard"] == pytest.approx(1e-7)
    pos = s["Pos"]
    assert s["Fraser_junction_start"] == pos - 100
    assert s["Fraser_psi5"] == pytest.approx(0.1)
    assert s["Fraser_rawCountsJnonsplit"] == 13
    assert s["Fraser_delta_jaccard"] == pytest.approx(-0.4)
    # Gene-level FRASER: the gene's best junction anywhere, here the same 1e-7 one.
    assert s["Fraser_GenePvalue"] == pytest.approx(1e-7)
    # Outrider joined on gene symbol, renamed to Outrider_*.
    o = rna.loc["OUTSIG"]
    assert o["Outrider_pValue"] == pytest.approx(1e-8)
    assert o["Outrider_zScore"] == pytest.approx(-4.2)
    assert o["Outrider_RawZscore"] == pytest.approx(-3.9)
    assert o["Outrider_rawcounts"] == 3
    # A variant with no overlapping junction and no gene entry has empty RNA columns.
    p = rna.loc["PATHO"]
    assert pd.isna(p["Fraser_pvaluesBetaBinomial_jaccard"]) and pd.isna(p["Fraser_junction_start"])
    assert pd.isna(p["Outrider_pValue"])
    # ASE joined on varId.
    assert p["ASE_ALT_RATIO"] == pytest.approx(0.95)
    assert p["ASE_PVAL"] == pytest.approx(1e-20)
    assert p["IS_MAE"] == 1
    assert p["ASE_REF_COUNT"] == 5 and p["ASE_ALT_COUNT"] == 95
    assert pd.isna(rna.loc["CH2", "ASE_ALT_RATIO"])
    # The neighbour gene named on the same junction ("SPLGENE;SPLNEIGHBOUR") did not leak.
    assert "SPLNEIGHBOUR" not in set(rna_cands.cands["geneSymbol"])


def test_fraser_junction_overlap_boundaries(rna_cands, world):
    rna = rna_cands.cands.set_index("name")
    # Junction [start, end] is inclusive at both ends in genome coordinates.
    assert "JEND_IN" in rna.index  # variant exactly at the junction's last base
    assert "JSTART_IN" in rna.index  # variant exactly at the first base
    assert "JEND_OUT" not in rna.index  # one base past the end
    assert "JSTART_OUT" not in rna.index  # one base before the start
    assert "JCHR_OUT" not in rna.index  # same coordinates, other chromosome
    for n in ("JEND_IN", "JSTART_IN"):
        assert rna.loc[n, "Fraser_pvaluesBetaBinomial_jaccard"] == pytest.approx(1e-9)
        assert _rules_split(rna.loc[n, "evidence_rules"]) == {"Strong RNA Evidence"}
    ref = world.ref.set_index("name")
    for n in ("JEND_IN", "JEND_OUT", "JSTART_OUT", "JSTART_IN", "JCHR_OUT"):
        assert 20 < ref.loc[n, "rank"] <= 100  # the probes differ only in RNA overlap


def test_rna_run_twice_gives_identical_output(world, moe_run, rna_cands, tmp_path):
    sheet = moe_run.sheet.iloc[:1].copy()
    sheet["analysis_name"] = "withrna"
    sheet["rna_splicing_path"] = str(world.splicing)
    sheet["rna_expression_path"] = str(world.expression)
    sheet["rna_ase_path"] = str(world.ase)
    again = DE.Candidates(sheet, tmp_path)
    pd.testing.assert_frame_equal(
        pd.read_feather(again.candidates_path[0]),
        pd.read_feather(rna_cands.sheet.candidates_path[0]),
        check_exact=True,
    )


def test_rna_overwrite_false_reuse_keeps_old_rna_selection(world, moe_run, tmp_path):
    sheet = moe_run.sheet.iloc[:1].copy()
    sheet["rna_splicing_path"] = str(world.splicing)
    first = DE.Candidates(sheet, tmp_path)
    p = Path(first.candidates_path[0])
    before = p.read_bytes()
    sheet["rna_expression_path"] = str(world.expression)
    again = DE.Candidates(sheet, tmp_path)
    assert p.read_bytes() == before
    assert "OUTSIG" not in set(_by_name(world, pd.read_feather(p))["name"])
    rebuilt = DE.Candidates(sheet, tmp_path, overwrite=True)
    assert "OUTSIG" in set(_by_name(world, pd.read_feather(rebuilt.candidates_path[0]))["name"])
    assert again.candidates_path[0] == rebuilt.candidates_path[0]


def test_each_rna_modality_alone_selects_only_its_own_variants(world, moe_run, tmp_path):
    base = moe_run.sheet.iloc[:1].copy()
    only_spl = base.assign(rna_splicing_path=str(world.splicing))
    only_exp = base.assign(rna_expression_path=str(world.expression))
    only_ase = base.assign(rna_ase_path=str(world.ase))
    got = {}
    for k, s in (("spl", only_spl), ("exp", only_exp), ("ase", only_ase)):
        r = DE.Candidates(s, tmp_path / k)
        got[k] = set(_by_name(world, pd.read_feather(r.candidates_path[0]))["name"].dropna())
    assert "SPLSIG" in got["spl"] and "OUTSIG" not in got["spl"]
    assert "OUTSIG" in got["exp"] and "SPLSIG" not in got["exp"]
    assert "SPLSIG" not in got["ase"] and "OUTSIG" not in got["ase"]


def test_splicing_table_with_no_overlap_with_any_variant(world, moe_run, tmp_path):
    far = pd.DataFrame([_junction(SAMPLE_ID, "chr22", 49_000_000, 49_000_500, "FARGENE", 1e-12)])
    path = tmp_path / "far.feather"
    far.to_feather(path)
    sheet = moe_run.sheet.iloc[:1].copy().assign(rna_splicing_path=str(path))
    res = DE.Candidates(sheet, tmp_path / "w")
    out = pd.read_feather(res.candidates_path[0])
    assert out["Fraser_pvaluesBetaBinomial_jaccard"].isna().all()
    assert "PATHO" in set(_by_name(world, out)["name"])
