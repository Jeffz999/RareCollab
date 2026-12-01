"""Long-span integration tests for Features: VCF preprocessing and feature generation.

Everything runs on a synthetic 4-contig genome with the real bcftools, tabix,
bgzip, samtools and GATK. Only the VEP container is replaced: a stand-in
``apptainer`` executable on PATH records what the container would have been
asked to do and writes a tiny VEP-shaped table.

Boundary of what can run here: ``GenerateFeatures`` runs for real through
step 3 (split, VEP call, HPO similarity). Step 4 (``ANNOTATE_BY_MODULES``)
needs the real AIM annotation databases and a full ``vep --everything`` table
with dbNSFP/REVEL/CADD/SpliceAI columns; steps 5-8 need the tier / expand /
diffusion / phrank reference trees. Step 9 (``run_var_to_gene_parallel``)
only needs a matrix and a score table, so it is exercised on its own.
"""

import gzip
import json
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pyreadr
import pytest

from RareCollab import Features
from RareCollab._lib._references import (
    FastaReferences,
    GnomadReferences,
    OmimReferences,
    VepReferences,
)

REPO = Path(__file__).resolve().parents[2]
COMPARE_RUNS = REPO / "scripts" / "compare_runs.py"
AIM_BIN = REPO / "src" / "RareCollab" / "_aim_bin"

CONTIGS = {"1": 600, "2": 400, "X": 300, "MT": 200}
GVCF_NAME = {"1": "chr1", "2": "chr2", "X": "chrX", "MT": "chrM", "Un_x": "chrUn_x"}
TRANSITION = {"A": "G", "C": "T", "G": "A", "T": "C"}
TRANSVERSION = {"A": "C", "C": "A", "G": "C", "T": "A"}
GENOTYPE_COLUMNS = "%CHROM\t%POS\t%ID\t%REF\t%ALT[\t%GT]\n"


# --------------------------------------------------------------------------
# Synthetic data builders
# --------------------------------------------------------------------------


@pytest.fixture(scope="module", autouse=True)
def tool_path():
    """Put the interpreter's env first on PATH, so bcftools/gatk resolve under plain pytest."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("PATH", f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}")
        yield


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw)


class Genome:
    """Seeded 4-contig reference with FASTA, .fai, GATK .dict and a chrmap file."""

    def __init__(self, root: Path):
        root.mkdir(parents=True, exist_ok=True)
        rng = random.Random(20240601)
        self.seq = {c: "".join(rng.choice("ACGT") for _ in range(n)) for c, n in CONTIGS.items()}
        self.fasta = root / "ref.fa"
        with open(self.fasta, "w") as fh:
            for contig, s in self.seq.items():
                fh.write(f">{contig}\n")
                for i in range(0, len(s), 60):
                    fh.write(s[i : i + 60] + "\n")
        run(["samtools", "faidx", str(self.fasta)])
        run(["gatk", "CreateSequenceDictionary", "-R", str(self.fasta)])
        self.fai = Path(str(self.fasta) + ".fai")
        self.dict = root / "ref.dict"
        self.chrmap = root / "chrmap.txt"
        self.chrmap.write_text("chr1 1\nchr2 2\nchrX X\nchrM MT\n")
        self.fasta_refs = FastaReferences(
            self.fasta, self.fai, self.dict, self.fasta, self.fai, self.dict
        )

    def ref(self, contig, pos):
        return self.seq[contig][pos - 1]

    def alleles(self, contig, pos, kind):
        ref = self.ref(contig, pos)
        return ref, (ref + "GG" if kind == "ins" else TRANSITION[ref])


def gvcf_header(sample):
    lines = [
        "##fileformat=VCFv4.2",
        '##ALT=<ID=NON_REF,Description="Represents any possible alternative allele">',
        '##FILTER=<ID=LowQual,Description="Low quality">',
        '##FORMAT=<ID=AD,Number=R,Type=Integer,Description="AD">',
        '##FORMAT=<ID=DP,Number=1,Type=Integer,Description="DP">',
        '##FORMAT=<ID=GQ,Number=1,Type=Integer,Description="GQ">',
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="GT">',
        '##FORMAT=<ID=MIN_DP,Number=1,Type=Integer,Description="MIN_DP">',
        '##FORMAT=<ID=PL,Number=G,Type=Integer,Description="PL">',
        '##FORMAT=<ID=SB,Number=4,Type=Integer,Description="SB">',
        '##INFO=<ID=DP,Number=1,Type=Integer,Description="DP">',
        '##INFO=<ID=END,Number=1,Type=Integer,Description="END">',
        '##INFO=<ID=MQ,Number=1,Type=Float,Description="MQ">',
        '##INFO=<ID=MQ_DP,Number=1,Type=Integer,Description="MQ_DP">',
        '##INFO=<ID=RAW_MQ,Number=1,Type=Float,Description="RAW_MQ">',
        '##INFO=<ID=RAW_MQandDP,Number=2,Type=Integer,Description="RAW_MQandDP">',
    ]
    lengths = {GVCF_NAME[c]: n for c, n in CONTIGS.items()} | {"chrUn_x": 100}
    lines += [f"##contig=<ID={c},length={n}>" for c, n in lengths.items()]
    lines.append(f"#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t{sample}")
    return lines


# PL order for ALT + <NON_REF>: 0/0, 0/1, 1/1, 0/2, 1/2, 2/2.
GVCF_CALLS = {
    "het": ("0/1", "300,0,350,400,450,900", "20,20,0"),
    "ins": ("0/1", "280,0,330,400,450,900", "22,18,0"),
    "hom": ("1/1", "900,100,0,900,100,900", "0,38,0"),
    # QUAL ~12: GenotypeGVCFs does not emit sites below its confidence threshold.
    "weak": ("0/1", "12,0,40,400,450,900", "20,20,0"),
}


def write_gvcf(path: Path, genome: Genome, sample: str, sites):
    """sites: [(contig, pos, kind)], kind in GVCF_CALLS. Gaps become <NON_REF> blocks."""
    rows = []
    by_contig = {}
    for contig, pos, kind in sorted(sites):
        by_contig.setdefault(contig, []).append((pos, kind))
    for contig in [*CONTIGS, "Un_x"]:
        if contig not in by_contig:
            continue
        name = GVCF_NAME[contig]
        cursor = 1
        for pos, kind in by_contig[contig]:
            if contig == "Un_x":
                ref, alt = "A", "G"
            else:
                ref, alt = genome.alleles(contig, pos, kind)
                if pos > cursor:
                    rows.append(_block(name, genome.ref(contig, cursor), cursor, pos - 1))
            gt, pl, ad = GVCF_CALLS[kind]
            rows.append(
                f"{name}\t{pos}\trs{name}{pos}\t{ref}\t{alt},<NON_REF>\t.\t.\t"
                f"DP=40;MQ=60;MQ_DP=40;RAW_MQ=144000;RAW_MQandDP=144000,40\t"
                f"GT:AD:DP:GQ:PL:SB\t{gt}:{ad}:40:99:{pl}:10,10,10,10"
            )
            cursor = pos + 1
        if contig != "Un_x" and cursor <= CONTIGS[contig]:
            rows.append(_block(name, genome.ref(contig, cursor), cursor, CONTIGS[contig]))
    path.write_text("\n".join([*gvcf_header(sample), *rows]) + "\n")
    return path


def _block(name, ref, start, end):
    return f"{name}\t{start}\t.\t{ref}\t<NON_REF>\t.\t.\tEND={end}\tGT:DP:GQ:MIN_DP:PL\t0/0:30:60:28:0,60,900"


def write_plain_vcf(path: Path, genome: Genome, sample: str, records, *, header_contigs=True):
    """records: [(contig, pos, filter, gt)] -> a regular (non-gVCF) VCF with chr-prefixed names."""
    lines = [
        "##fileformat=VCFv4.2",
        '##FILTER=<ID=LowQual,Description="Low quality">',
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="GT">',
    ]
    if header_contigs:
        lines += [f"##contig=<ID={GVCF_NAME[c]},length={n}>" for c, n in CONTIGS.items()]
        lines.append("##contig=<ID=chrUn_x,length=100>")
    lines.append(f"#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t{sample}")
    order = [*CONTIGS, "Un_x"]
    for contig, pos, flt, gt in sorted(records, key=lambda r: (order.index(r[0]), r[1])):
        ref, alt = ("A", "G") if contig == "Un_x" else genome.alleles(contig, pos, "snv")
        lines.append(f"{GVCF_NAME[contig]}\t{pos}\t.\t{ref}\t{alt}\t50\t{flt}\t.\tGT\t{gt}")
    path.write_text("\n".join(lines) + "\n")
    return path


def write_sites_vcf(path: Path, genome: Genome, sites):
    """sites: [(contig, pos, alt)] -> bgzipped, tabix-indexed sites-only VCF with plain contig names."""
    lines = ["##fileformat=VCFv4.2"]
    lines += [f"##contig=<ID={c},length={n}>" for c, n in CONTIGS.items()]
    lines.append("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO")
    for contig, pos, alt in sorted(sites, key=lambda s: (list(CONTIGS).index(s[0]), s[1])):
        lines.append(f"{contig}\t{pos}\t.\t{genome.ref(contig, pos)}\t{alt}\t.\t.\t.")
    plain = path.with_suffix("")
    plain.write_text("\n".join(lines) + "\n")
    run(["bgzip", "-f", str(plain)])
    run(["tabix", "-f", "-p", "vcf", str(path)])
    return path


def bgzip_with_index(src: Path) -> Path:
    out = Path(str(src) + ".gz")
    with open(out, "wb") as fh:
        subprocess.run(["bgzip", "-c", str(src)], check=True, stdout=fh)
    run(["tabix", "-f", "-p", "vcf", str(out)])
    return out


def calls(vcf):
    """Records of a VCF as (chrom, pos, id, ref, alt, gt...) strings, via the real bcftools."""
    out = run(["bcftools", "query", "-f", GENOTYPE_COLUMNS, str(vcf)]).stdout
    return [tuple(line.split("\t")) for line in out.splitlines()]


def expect(genome, contig, pos, kind, gt, *, vid="."):
    ref, alt = genome.alleles(contig, pos, kind)
    return (contig, str(pos), vid, ref, alt, gt)


def normalized(genome, contig, pos, kind, gt):
    ref, alt = genome.alleles(contig, pos, kind)
    return expect(genome, contig, pos, kind, gt, vid=f"{contig}_{pos}_{ref}_{alt}")


# Sample S1: a gVCF. S2: a regular, gzip-but-not-BGZF VCF with chr-prefixed names.
S1_SITES = [
    ("1", 100, "het"),
    ("1", 300, "hom"),
    ("1", 450, "ins"),
    ("2", 120, "het"),
    ("2", 200, "het"),  # in the gnomAD genome blacklist
    ("2", 300, "weak"),  # below GenotypeGVCFs' emit threshold
    ("X", 50, "hom"),  # in the gnomAD exome blacklist
    ("MT", 100, "hom"),  # mitochondrial
    ("Un_x", 10, "hom"),  # unplaced contig
]
S2_RECORDS = [
    ("1", 100, "PASS", "1/1"),
    ("1", 350, "LowQual", "0/1"),
    ("1", 400, "PASS", "0/0"),
    ("2", 200, "PASS", "0/1"),  # genome blacklist
    ("2", 250, "PASS", "0|1"),
    ("X", 50, "PASS", "1/1"),  # exome blacklist
    ("MT", 100, "PASS", "1/1"),
    ("Un_x", 10, "PASS", "1/1"),
]


@pytest.fixture(scope="module")
def genome(tmp_path_factory):
    return Genome(tmp_path_factory.mktemp("genome"))


@pytest.fixture(scope="module")
def inputs(genome, tmp_path_factory):
    root = tmp_path_factory.mktemp("inputs")
    s1 = write_gvcf(root / "S1.g.vcf", genome, "S1", S1_SITES)  # plain text on purpose
    plain = write_plain_vcf(root / "S2.vcf", genome, "S2", S2_RECORDS)
    s2 = root / "S2.vcf.gz"
    with gzip.open(s2, "wt") as fh:  # regular gzip, NOT BGZF
        fh.write(plain.read_text())
    s1_bgz = bgzip_with_index(s1)
    s2_bgz = bgzip_with_index(plain)
    # Blacklists: genome-only, exome-only, and a same-position site with a different ALT.
    gnomad = GnomadReferences(
        genome_vcf=write_sites_vcf(
            root / "genome_bl.vcf.gz",
            genome,
            [
                ("2", 200, genome.alleles("2", 200, "snv")[1]),
                ("1", 100, TRANSVERSION[genome.ref("1", 100)]),
            ],
        ),
        genome_tbi=root / "genome_bl.vcf.gz.tbi",
        exome_vcf=write_sites_vcf(
            root / "exome_bl.vcf.gz", genome, [("X", 50, genome.alleles("X", 50, "snv")[1])]
        ),
        exome_tbi=root / "exome_bl.vcf.gz.tbi",
    )
    return SimpleNamespace(s1=s1, s2=s2, s1_bgz=s1_bgz, s2_bgz=s2_bgz, gnomad=gnomad)


def sheet(inputs):
    return pd.DataFrame({"sampleID": ["S1", "S2"], "vcf_path": [inputs.s1, inputs.s2]})


def refs(genome, inputs):
    return SimpleNamespace(chrmap_file=genome.chrmap, gnomad=inputs.gnomad)


def tree_snapshot(root: Path):
    return {p: p.stat().st_mtime_ns for p in root.rglob("*") if p.is_file()}


# --------------------------------------------------------------------------
# CONVERT_GVCF
# --------------------------------------------------------------------------


def test_convert_gvcf_end_to_end_gives_regular_indexed_vcf(genome, inputs, tmp_path):
    vcf, tbi = Features.CONVERT_GVCF(inputs.s1_bgz, "S1", tmp_path, genome.fasta, genome.chrmap)

    # Only variant sites with the genotypes the gVCF carried; ids cleared; names renamed.
    assert calls(vcf) == [
        expect(genome, "1", 100, "het", "0/1"),
        expect(genome, "1", 300, "hom", "1/1"),
        expect(genome, "1", 450, "ins", "0/1"),
        expect(genome, "2", 120, "het", "0/1"),
        expect(genome, "2", 200, "het", "0/1"),
        expect(genome, "X", 50, "hom", "1/1"),
    ]
    # Regular VCF: no gVCF reference blocks, no <NON_REF> allele left anywhere.
    text = run(["bcftools", "view", str(vcf)]).stdout
    assert "<NON_REF>" not in text.replace("##ALT=<ID=NON_REF", "")
    assert "END=" not in "".join(ln for ln in text.splitlines() if not ln.startswith("##"))
    # GATK's low-QUAL filter ran: every emitted record is marked as passing.
    filters = run(["bcftools", "query", "-f", "%FILTER\n", str(vcf)]).stdout.split()
    assert set(filters) == {"PASS"}

    # Indexed: the .tbi lists the contigs and a region query returns the right record.
    assert tbi.exists()
    assert run(["tabix", "-l", str(vcf)]).stdout.split() == ["1", "2", "X"]
    hit = run(["bcftools", "view", "-H", "-r", "2:120", str(vcf)]).stdout.splitlines()
    assert [row.split("\t")[1] for row in hit] == ["120"]

    # No scratch step files left behind.
    assert not list(vcf.parent.glob("step*"))


def test_convert_gvcf_keeps_only_standard_chromosomes(genome, inputs, tmp_path):
    vcf, _ = Features.CONVERT_GVCF(inputs.s1_bgz, "S1", tmp_path, genome.fasta, genome.chrmap)
    chroms = {rec[0] for rec in calls(vcf)}
    assert chroms == {"1", "2", "X"}
    # The gVCF did carry mitochondrial and unplaced-contig calls: the input is not trivially clean.
    assert {rec[0] for rec in calls(inputs.s1_bgz)} >= {"chrM", "chrUn_x"}


def test_convert_gvcf_second_call_reuses_outputs_unless_overwrite(genome, inputs, tmp_path):
    vcf, tbi = Features.CONVERT_GVCF(inputs.s1_bgz, "S1", tmp_path, genome.fasta, genome.chrmap)
    before = tree_snapshot(tmp_path)
    first_calls = calls(vcf)

    vcf2, tbi2 = Features.CONVERT_GVCF(
        inputs.s1_bgz, "S1", tmp_path, genome.fasta, genome.chrmap, overwrite=False
    )
    assert (vcf2, tbi2) == (vcf, tbi)
    assert tree_snapshot(tmp_path) == before  # nothing rewritten, nothing added

    Features.CONVERT_GVCF(
        inputs.s1_bgz, "S1", tmp_path, genome.fasta, genome.chrmap, overwrite=True
    )
    after = tree_snapshot(tmp_path)
    assert after[vcf] > before[vcf] and after[tbi] > before[tbi]  # rebuilt
    assert calls(vcf) == first_calls  # to the same answer


def test_convert_gvcf_passes_regular_vcf_through_as_symlink(genome, inputs, tmp_path):
    vcf, tbi = Features.CONVERT_GVCF(inputs.s2_bgz, "S2", tmp_path, genome.fasta, genome.chrmap)

    assert vcf.is_symlink() and tbi.is_symlink()
    assert vcf.resolve() == Path(inputs.s2_bgz).resolve()
    assert tbi.resolve() == Path(str(inputs.s2_bgz) + ".tbi").resolve()
    # Untouched content: still chr-prefixed, still every record (no renaming, no filtering).
    assert calls(vcf) == calls(inputs.s2_bgz)
    assert {rec[0] for rec in calls(vcf)} >= {"chr1", "chrM", "chrUn_x"}
    metadata = json.loads((vcf.parent / "CONVERT_GVCF.metadata.json").read_text())
    assert metadata["is_gvcf"] is False


def test_convert_gvcf_requires_index_reference_and_chrmap(genome, inputs, tmp_path):
    unindexed = tmp_path / "noindex.vcf.gz"
    shutil.copy(inputs.s1_bgz, unindexed)
    with pytest.raises(FileNotFoundError):
        Features.CONVERT_GVCF(unindexed, "S1", tmp_path / "w", genome.fasta, genome.chrmap)
    with pytest.raises(FileNotFoundError):
        Features.CONVERT_GVCF(
            inputs.s1_bgz, "S1", tmp_path / "w", tmp_path / "missing.fa", genome.chrmap
        )
    with pytest.raises(FileNotFoundError):
        Features.CONVERT_GVCF(
            inputs.s1_bgz, "S1", tmp_path / "w", genome.fasta, tmp_path / "missing.txt"
        )


# --------------------------------------------------------------------------
# Single-step filters
# --------------------------------------------------------------------------


def test_filter_unpassed_falls_back_to_unfiltered_when_nothing_passes(genome, tmp_path):
    only_filtered = write_plain_vcf(
        tmp_path / "lowq.vcf",
        genome,
        "S9",
        [("1", 100, "LowQual", "0/1"), ("2", 250, "LowQual", "1/1")],
    )
    bgz = bgzip_with_index(only_filtered)
    vcf, tbi = Features.FILTER_UNPASSED(bgz, "S9", tmp_path / "w")
    # Nothing is PASS, so the pipeline keeps the unfiltered calls instead of emptying the sample.
    assert calls(vcf) == calls(bgz) and len(calls(vcf)) == 2
    assert tbi.exists()


def test_filter_unpassed_drops_failed_records_when_some_pass(genome, tmp_path):
    mixed = write_plain_vcf(
        tmp_path / "mix.vcf",
        genome,
        "S9",
        [("1", 100, "PASS", "0/1"), ("2", 250, "LowQual", "1/1")],
    )
    vcf, _ = Features.FILTER_UNPASSED(bgzip_with_index(mixed), "S9", tmp_path / "w")
    assert [(c, p) for c, p, *_ in calls(vcf)] == [("chr1", "100")]


# --------------------------------------------------------------------------
# ProcessVCF: full preprocessing for two samples
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def process_run_a(genome, inputs, tmp_path_factory):
    work = tmp_path_factory.mktemp("run_a")
    out = Features.ProcessVCF(sheet(inputs), work, refs(genome, inputs), genome.fasta_refs)
    return work, out


@pytest.fixture(scope="module")
def process_run_b(genome, inputs, tmp_path_factory):
    work = tmp_path_factory.mktemp("run_b")
    out = Features.ProcessVCF(
        sheet(inputs), work, refs(genome, inputs), genome.fasta_refs, max_workers=2
    )
    return work, out


S1_FINAL = [
    ("1", 100, "het", "0/1"),
    ("1", 300, "hom", "1/1"),
    ("1", 450, "ins", "0/1"),
    ("2", 120, "het", "0/1"),
]


def test_process_vcf_final_calls_per_sample(genome, process_run_a):
    _, out = process_run_a
    final = dict(zip(out["sampleID"], out["final_vcf_path"], strict=True))

    # S1 (gVCF): converted, stripped of MT/unplaced, blacklisted 2:200 and X:50 gone, ids normalised.
    assert calls(final["S1"]) == [normalized(genome, *s) for s in S1_FINAL]
    # S2 (gzip VCF): LowQual, 0/0, MT, unplaced, and both blacklisted sites gone; phased GT kept.
    assert calls(final["S2"]) == [
        normalized(genome, "1", 100, "snv", "1/1"),
        normalized(genome, "2", 250, "snv", "0|1"),
    ]
    for vcf in final.values():
        assert Path(str(vcf) + ".tbi").exists()


def test_process_vcf_blacklist_matches_alleles_not_just_positions(genome, process_run_a):
    # The genome blacklist has 1:100 with a different ALT than the samples carry: must stay.
    _, out = process_run_a
    kept = {rec[1] for rec in calls(out.loc[0, "final_vcf_path"])}
    assert "100" in kept
    assert {"200"}.isdisjoint(kept)


def test_process_vcf_samplesheet_records_each_stage(process_run_a):
    work, out = process_run_a
    for col in [
        "bgzip_vcf_path",
        "nog_vcf_path",
        "chrid_vcf_path",
        "filt_vcf_path",
        "filt_nonref_vcf_path",
        "filt_rmMT_vcf_path",
        "filt_rmBL_vcf_path",
        "final_vcf_path",
    ]:
        assert out[col].map(lambda p: Path(p).exists()).all(), col
        assert out[col].map(lambda p: Path(p).is_relative_to(work)).all(), col
    # Original sheet columns are preserved, in row order.
    assert list(out["sampleID"]) == ["S1", "S2"]


def test_process_vcf_second_run_reuses_and_overwrite_rebuilds(genome, inputs, process_run_a):
    work, first = process_run_a
    before = tree_snapshot(work)
    again = Features.ProcessVCF(sheet(inputs), work, refs(genome, inputs), genome.fasta_refs)
    assert tree_snapshot(work) == before
    pd.testing.assert_frame_equal(again, first)

    rebuilt = Features.ProcessVCF(
        sheet(inputs), work, refs(genome, inputs), genome.fasta_refs, overwrite=True
    )
    after = tree_snapshot(work)
    final = Path(first.loc[0, "final_vcf_path"])
    assert after[final] > before[final]
    assert [calls(p) for p in rebuilt["final_vcf_path"]] == [
        calls(p) for p in first["final_vcf_path"]
    ]


def test_process_vcf_without_intermediates_keeps_final_only(genome, inputs, tmp_path):
    out = Features.ProcessVCF(
        sheet(inputs).iloc[[1]].reset_index(drop=True),
        tmp_path,
        refs(genome, inputs),
        genome.fasta_refs,
        keep_intermediate=False,
    )
    sample_dir = tmp_path / "process_vcf" / "S2"
    assert not list(sample_dir.glob("*.filt.vcf.gz*"))
    assert not list(sample_dir.glob("*.filt.nonref.vcf.gz*"))
    assert not list(sample_dir.glob("*.filt.rmMT.vcf.gz*"))
    assert {"filt_vcf_path", "filt_nonref_vcf_path", "filt_rmMT_vcf_path"}.isdisjoint(out.columns)
    assert calls(out.loc[0, "final_vcf_path"]) == [
        normalized(genome, "1", 100, "snv", "1/1"),
        normalized(genome, "2", 250, "snv", "0|1"),
    ]


def test_process_vcf_fails_loudly_when_nothing_but_reference_calls(genome, inputs, tmp_path):
    ref_only = write_plain_vcf(
        tmp_path / "S3.vcf", genome, "S3", [("1", 100, "PASS", "0/0"), ("2", 250, "PASS", "0/0")]
    )
    sheet3 = pd.DataFrame({"sampleID": ["S3"], "vcf_path": [ref_only]})
    with pytest.raises(RuntimeError):
        Features.ProcessVCF(sheet3, tmp_path / "w", refs(genome, inputs), genome.fasta_refs)


def test_process_vcf_fails_for_missing_input(genome, inputs, tmp_path):
    bad = pd.DataFrame({"sampleID": ["S4"], "vcf_path": [tmp_path / "nope.vcf.gz"]})
    with pytest.raises(RuntimeError):
        Features.ProcessVCF(bad, tmp_path / "w", refs(genome, inputs), genome.fasta_refs)


# --------------------------------------------------------------------------
# Determinism: scripts/compare_runs.py
# --------------------------------------------------------------------------


def compare(a, b):
    return subprocess.run(
        [sys.executable, str(COMPARE_RUNS), str(a), str(b)], capture_output=True, text=True
    )


def test_same_input_in_two_work_dirs_compares_equal(process_run_a, process_run_b):
    # B also ran with a different worker count: results must not depend on scheduling.
    result = compare(process_run_a[0], process_run_b[0])
    assert result.returncode == 0, result.stdout


def test_compare_runs_ignores_own_root_but_not_other_paths(tmp_path):
    def tree(name, root_key, other):
        d = tmp_path / name
        d.mkdir()
        (d / "meta.json").write_text(json.dumps({"out": f"{d}/{root_key}.vcf.gz", "in": other}))
        return d

    same = compare(tree("a1", "x", "/data/in.vcf"), tree("b1", "x", "/data/in.vcf"))
    assert same.returncode == 0, same.stdout
    differ = compare(tree("a2", "x", "/data/one.vcf"), tree("b2", "x", "/data/two.vcf"))
    assert differ.returncode == 1 and "DIFF meta.json" in differ.stdout


def test_compare_runs_flags_a_changed_call(genome, inputs, process_run_a, tmp_path):
    # Negative control: same sample id, one genotype changed -> compare_runs must object.
    changed = write_plain_vcf(
        tmp_path / "S2.vcf",
        genome,
        "S2",
        [(c, p, f, "0/1" if (c, p) == ("1", 100) else gt) for c, p, f, gt in S2_RECORDS],
    )
    work_c = tmp_path / "run_c"
    Features.ProcessVCF(
        pd.DataFrame({"sampleID": ["S2"], "vcf_path": [changed]}),
        work_c,
        refs(genome, inputs),
        genome.fasta_refs,
    )
    result = compare(process_run_a[0], work_c)
    assert result.returncode == 1
    assert "DIFF process_vcf/S2/S2.filt.rmBL.vcf.gz" in result.stdout


# --------------------------------------------------------------------------
# GenerateFeatures, up to the VEP container and the AIM annotation databases
# --------------------------------------------------------------------------

FAKE_APPTAINER = """#!{python}
import gzip, json, os, sys

argv = sys.argv[1:]
inp = argv[argv.index("--input_file") + 1]
out = argv[argv.index("--output_file") + 1]
with gzip.open(inp, "rt") as fh:
    rows = [ln.split("\\t")[:5] for ln in fh if not ln.startswith("#")]
chroms = sorted({{r[0] for r in rows}})
with open(os.environ["FAKE_APPTAINER_LOG"], "a") as log:
    log.write(json.dumps({{"argv": argv, "chroms": chroms, "n": len(rows), "input": inp}}) + "\\n")
if os.environ.get("FAKE_VEP_FAIL_ON") in chroms:
    print("fake vep: simulated crash")
    sys.exit(3)
with open(out, "w") as fh:
    fh.write("## fake VEP table\\n#Uploaded_variation\\tLocation\\tAllele\\n")
    for r in rows:
        fh.write(f"{{r[2]}}\\t{{r[0]}}:{{r[1]}}\\t{{r[4]}}\\n")
"""


class FakeContainer:
    def __init__(self, log: Path):
        self.log = log

    def invocations(self):
        if not self.log.exists():
            return []
        return [json.loads(line) for line in self.log.read_text().splitlines()]


@pytest.fixture
def container(tmp_path, monkeypatch):
    """Stand-in for apptainer: records each `exec ... vep` request, writes a small VEP-shaped table."""
    bindir = tmp_path / "fakebin"
    bindir.mkdir()
    exe = bindir / "apptainer"
    exe.write_text(FAKE_APPTAINER.format(python=sys.executable))
    exe.chmod(0o755)
    log = tmp_path / "apptainer.jsonl"
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_APPTAINER_LOG", str(log))
    monkeypatch.delenv("FAKE_VEP_FAIL_ON", raising=False)
    return FakeContainer(log)


def vep_references(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    (root / "plugins").mkdir(exist_ok=True)
    (root / "cache").mkdir(exist_ok=True)
    files = {n: root / n for n in ["g.vcf.gz", "c.vcf.gz", "h.vcf.gz", "r", "s", "i", "cadd", "db"]}
    return VepReferences(
        cache_dir=root / "cache",
        plugins_dir=root / "plugins" / "Plugins",
        custom_gnomad=files["g.vcf.gz"],
        custom_clinvar=files["c.vcf.gz"],
        custom_hgmd=files["h.vcf.gz"],
        plugin_revel=files["r"],
        plugin_spliceai_snv=files["s"],
        plugin_spliceai_indel=files["i"],
        plugin_cadd=files["cadd"],
        plugin_dbnsfp=files["db"],
        index_files=[],
    )


HPO_OBO = """format-version: 1.2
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
id: HP:0000252
name: Microcephaly
is_a: HP:0000707

[Term]
id: HP:0000478
name: Abnormality of the eye
is_a: HP:0000118
"""


def omim_references(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    obo = root / "hp.obo"
    obo.write_text(HPO_OBO)
    hgmd = root / "hgmd_phen.tsv"
    pd.DataFrame(
        {
            "acc_num": ["CM1", "CM2"],
            "phen_id": [1, 2],
            "gene_sym": ["GENEA", "GENEB"],
            "hpo_id": ["HP:0001250", "HP:0000252"],
        }
    ).to_csv(hgmd, sep="\t", index=False)
    pheno = root / "omim_pheno.tsv"
    pd.DataFrame(
        {
            "OMIM_ID": [100001, 100002, 100003],
            "DiseaseName": ["Seizure syndrome", "Small head syndrome", "Eye syndrome"],
            "HPO_ID": ["HP:0001250", "HP:0000252", "HP:0000478"],
        }
    ).to_csv(pheno, sep="\t", index=False)
    genemap = root / "genemap2.rds"
    pyreadr.write_rds(
        str(genemap),
        pd.DataFrame(
            {
                "Pheno_ID": [100001, 100002, 100003],
                "Approved_Gene_Symbol": ["GENEA", "GENEB", "GENEC"],
                "Ensembl_Gene_ID": ["ENSG1", "ENSG2", "ENSG3"],
                "Entrez_Gene_ID": [1, 2, 3],
            }
        ),
    )
    return OmimReferences(
        omim_hgmd_phen=hgmd, omim_obo=obo, omim_genemap2=genemap, omim_pheno=pheno
    )


def feature_references(root: Path):
    annot = root / "annotate"
    annot.mkdir(parents=True, exist_ok=True)  # real AIM databases are not available here
    return SimpleNamespace(
        omim=omim_references(root / "omim"),
        vep=vep_references(root / "vep"),
        ref_annot_dir=annot,
        aim_bin_dir=AIM_BIN,
    )


@pytest.fixture
def final_sheet(process_run_a, tmp_path):
    _, out = process_run_a
    hpo = tmp_path / "patient.hpo.txt"
    hpo.write_text("HP:0001250\n")
    sheet_ = out[["sampleID", "final_vcf_path"]].copy()
    sheet_["hpo_path"] = str(hpo)
    return sheet_


def test_split_vcf_by_chromosome_writes_one_file_per_chromosome(genome, process_run_a, tmp_path):
    _, out = process_run_a
    parts = Features.SPLIT_VCF_BY_CHROMOSOME(out.loc[0, "final_vcf_path"], "S1", tmp_path)

    assert sorted(p.name for p in parts) == ["chr1.vcf.gz", "chr2.vcf.gz"]
    by_name = {p.name: calls(p) for p in parts}
    assert by_name["chr1.vcf.gz"] == [normalized(genome, *s) for s in S1_FINAL if s[0] == "1"]
    assert by_name["chr2.vcf.gz"] == [normalized(genome, *s) for s in S1_FINAL if s[0] == "2"]
    # Re-running without overwrite returns the existing files untouched.
    before = tree_snapshot(tmp_path)
    again = Features.SPLIT_VCF_BY_CHROMOSOME(out.loc[0, "final_vcf_path"], "S1", tmp_path)
    assert sorted(again) == sorted(parts) and tree_snapshot(tmp_path) == before


def test_annotate_by_vep_sends_the_chromosome_vcf_to_the_container(
    genome, process_run_a, container, tmp_path
):
    _, out = process_run_a
    chr_vcfs = Features.SPLIT_VCF_BY_CHROMOSOME(out.loc[1, "final_vcf_path"], "S2", tmp_path)
    chr2 = next(p for p in chr_vcfs if p.name == "chr2.vcf.gz")
    vep_refs = SimpleNamespace(vep=vep_references(tmp_path / "vepref"))
    images = SimpleNamespace(vep=tmp_path / "vep.sif")

    txt = Features.ANNOTATE_BY_VEP(
        chr2, "S2", tmp_path, vep_refs, genome.fasta_refs, images, "hg38"
    )

    assert txt == tmp_path / "features" / "S2" / "chr2.vep.txt" and txt.exists()
    (call,) = container.invocations()
    assert call["chroms"] == ["2"] and call["n"] == 1  # exactly the chr2 record went in
    argv = call["argv"]
    assert argv[argv.index("--assembly") + 1] == "GRCh38"
    assert f"{tmp_path}:{tmp_path}" in argv  # the work dir is mounted, so output can be written

    # hg19 asks for GRCh37; anything else is rejected before the container is touched.
    Features.ANNOTATE_BY_VEP(
        chr2, "S2", tmp_path, vep_refs, genome.fasta_refs, images, "hg19", overwrite=True
    )
    argv19 = container.invocations()[-1]["argv"]
    assert argv19[argv19.index("--assembly") + 1] == "GRCh37"
    n_calls = len(container.invocations())
    with pytest.raises(ValueError):
        Features.ANNOTATE_BY_VEP(
            chr2, "S2", tmp_path, vep_refs, genome.fasta_refs, images, "hg18", overwrite=True
        )
    assert len(container.invocations()) == n_calls


def test_annotate_by_vep_reuses_output_without_calling_container(
    genome, process_run_a, container, tmp_path
):
    _, out = process_run_a
    chr1 = Features.SPLIT_VCF_BY_CHROMOSOME(out.loc[1, "final_vcf_path"], "S2", tmp_path)[0]
    vep_refs = SimpleNamespace(vep=vep_references(tmp_path / "vepref"))
    images = SimpleNamespace(vep=tmp_path / "vep.sif")
    args = (chr1, "S2", tmp_path, vep_refs, genome.fasta_refs, images, "hg38")

    Features.ANNOTATE_BY_VEP(*args)
    Features.ANNOTATE_BY_VEP(*args)
    assert len(container.invocations()) == 1
    Features.ANNOTATE_BY_VEP(*args, overwrite=True)
    assert len(container.invocations()) == 2


def test_annotate_by_vep_container_crash_is_reported_with_a_log(
    genome, process_run_a, container, tmp_path, monkeypatch
):
    _, out = process_run_a
    chr2 = next(
        p
        for p in Features.SPLIT_VCF_BY_CHROMOSOME(out.loc[1, "final_vcf_path"], "S2", tmp_path)
        if p.name == "chr2.vcf.gz"
    )
    monkeypatch.setenv("FAKE_VEP_FAIL_ON", "2")
    with pytest.raises(subprocess.CalledProcessError):
        Features.ANNOTATE_BY_VEP(
            chr2,
            "S2",
            tmp_path,
            SimpleNamespace(vep=vep_references(tmp_path / "vepref")),
            genome.fasta_refs,
            SimpleNamespace(vep=tmp_path / "vep.sif"),
            "hg38",
        )
    assert "simulated crash" in (tmp_path / "features" / "S2" / "chr2.vep.log").read_text()
    assert not (tmp_path / "features" / "S2" / "chr2.vep.txt").exists()


def test_generate_features_runs_through_hpo_similarity_then_stops_at_annotation_modules(
    genome, final_sheet, container, tmp_path
):
    work = tmp_path / "features_run"
    with pytest.raises(RuntimeError, match="ANNOTATE_BY_MODULES"):
        Features.GenerateFeatures(
            final_sheet,
            work,
            feature_references(tmp_path / "refs"),
            genome.fasta_refs,
            SimpleNamespace(vep=tmp_path / "vep.sif"),
            "hg38",
        )

    # Step 1: per-chromosome VCFs, each only that chromosome's calls.
    s1_dir = work / "features" / "S1"
    assert calls(s1_dir / "chr1.vcf.gz") == [
        normalized(genome, *s) for s in S1_FINAL if s[0] == "1"
    ]
    assert calls(work / "features" / "S2" / "chr2.vcf.gz") == [
        normalized(genome, "2", 250, "snv", "0|1")
    ]
    # Step 2: one container request per (sample, chromosome), each seeing a single chromosome.
    seen = sorted(
        (Path(c["input"]).parent.name, tuple(c["chroms"])) for c in container.invocations()
    )
    assert seen == [("S1", ("1",)), ("S1", ("2",)), ("S2", ("1",)), ("S2", ("2",))]
    assert all(
        (work / "features" / s / f"chr{c}.vep.txt").exists() for s in ("S1", "S2") for c in "12"
    )

    # Step 3: HPO similarity (Lin, best-match average). Patient has Seizure only.
    dx = pd.read_csv(s1_dir / "S1-dx", sep="\t")
    scores = dict(zip(dx["Gene_Symbol"], dx["Similarity_Score"], strict=True))
    assert scores["GENEA"] == pytest.approx(1.0)  # identical term
    assert scores["GENEB"] == pytest.approx(0.3869, abs=1e-3)  # shares "nervous system": ln2/ln6
    assert scores["GENEC"] == pytest.approx(
        0.1018, abs=1e-3
    )  # only the root phenotype: ln(6/5)/ln6
    assert list(dx["Similarity_Score"]) == sorted(dx["Similarity_Score"], reverse=True)
    cz = pd.read_csv(s1_dir / "S1-cz", sep="\t")
    assert cz.sort_values("Similarity_Score", ascending=False)["gene_sym"].tolist() == [
        "GENEA",
        "GENEB",
    ]
    # Both samples share the patient HPO file here, so S2 gets the same ranking from its own dir.
    assert (work / "features" / "S2" / "S2-dx").exists()


def test_generate_features_stops_before_hpo_when_vep_fails(
    genome, final_sheet, container, tmp_path, monkeypatch
):
    monkeypatch.setenv("FAKE_VEP_FAIL_ON", "2")
    work = tmp_path / "features_run"
    with pytest.raises(RuntimeError, match="ANNOTATE_BY_VEP"):
        Features.GenerateFeatures(
            final_sheet,
            work,
            feature_references(tmp_path / "refs"),
            genome.fasta_refs,
            SimpleNamespace(vep=tmp_path / "vep.sif"),
            "hg38",
        )
    assert not list((work / "features").glob("*/*-dx"))
    assert not (work / "samplesheet_with_paths.csv").exists()


# --------------------------------------------------------------------------
# Step 9 of GenerateFeatures: variant-to-gene join
# --------------------------------------------------------------------------


def test_var_to_gene_picks_the_best_transcript_per_gene(tmp_path):
    pd.DataFrame(
        {
            "gene_name": ["GENEA", "GENEB", "LNCX"],
            "gene_type": ["protein_coding", "protein_coding", "lncRNA"],
        }
    ).to_feather(tmp_path / "gencode.feather")
    pd.DataFrame({"transcript_id": ["ENST0002.3"]}).to_feather(tmp_path / "mane.feather")
    work = tmp_path / "merged" / "S1"
    work.mkdir(parents=True)
    pd.DataFrame(
        {"varId": ["v1", "v2", "v3"], "feat_a": [0.5, 0.25, 0.75], "feat_b": [1, 2, 3]}
    ).to_csv(work / "matrix.txt", sep="\t", index=False)
    pd.DataFrame(
        {
            "geneSymbol": ["GENEA", "GENEA", "LNCX", "GENEB", "LNCX"],
            "varId": ["v1", "v1", "v1", "v2", "v3"],
            "HGVSc": [
                "ENST0001.1:c.1A>G",  # has protein change, not MANE: score 3
                "ENST0002.3:c.5A>T",  # MANE, no protein change: score 5
                "ENST0009.1:n.7A>G",
                "ENST0004.2:c.9C>T",
                "ENST0009.1:n.8A>G",
            ],
            "HGVSp": ["p.Lys1Arg", "-", "-", "p.Pro3Leu", "-"],
        }
    ).to_csv(work / "scores_long.txt.gz", sep="\t", index=False)
    sheet_ = pd.DataFrame(
        {
            "sampleID": ["S1"],
            "matrix_txt_path": [str(work / "matrix.txt")],
            "scores_long_path": [str(work / "scores_long.txt.gz")],
        }
    )
    references = SimpleNamespace(
        rarecollab=SimpleNamespace(
            gencode_annot=tmp_path / "gencode.feather", mane_transcript=tmp_path / "mane.feather"
        )
    )

    paths = Features.run_var_to_gene_parallel(sheet_, references, max_workers=1)

    out_path = Path(paths[0])
    assert out_path == work / "S1.vartogene.feather"
    got = pd.read_feather(out_path).sort_values("varId").reset_index(drop=True)
    # v3 only maps to a non-coding gene -> dropped; v1 keeps the MANE transcript for GENEA only.
    assert got[["varId", "geneSymbol", "HGVSc", "feat_a"]].values.tolist() == [
        ["v1", "GENEA", "ENST0002.3:c.5A>T", 0.5],
        ["v2", "GENEB", "ENST0004.2:c.9C>T", 0.25],
    ]
    assert set(got["identifier"]) == {"S1"} and set(got["is_causal"]) == {0}

    # A rerun without overwrite leaves the file alone.
    before = out_path.stat().st_mtime_ns
    Features.run_var_to_gene_parallel(sheet_, references, max_workers=1)
    assert out_path.stat().st_mtime_ns == before
