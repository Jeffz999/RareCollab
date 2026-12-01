"""End-to-end run of the LLM-judge stage against a stub llama.cpp server.

Drives, through their public functions and in README order: DatabaseAgent,
InSilicoAgent, PhenotypeAgent (Preprocessing, HPO, OMIM, Literature) and
Integration.Review. The inputs are the files DiagnosticEngine.Candidates
would have left behind, built here from synthetic genes, variants and HPO
terms. Only the outside world is stubbed: the llama.cpp HTTP server, and NCBI
(ClinVar and PubMed over HTTP, Entrez esearch/efetch). Everything else runs
for real.

Cast of the synthetic cohort (S1, S2 are patients):

  GENEA  1_100_C_T   strong in every agent's eyes; in ClinVar as pathogenic.
                     Deliberately NOT the Diagnostic Engine's best rank, so
                     ranking first has to come from the agents' evidence.
  GENEB  1_200_G_A   ClinVar says benign; OMIM says the patient lacks a
                     required feature ("Impossible"); splice-consequence.
  GENEC  2_100_A_C   not in ClinVar; no HPO annotation -> literature search.
  GENED  2_200_T_G   no HPO annotation, PubMed finds nothing; recessive and
                     homozygous with no partner -> inheritance mismatch.
  GENEE  3_100_CAC_C HPO-annotated; a deletion inside a (CA)n repeat; ranked
                     below the in-silico review cut-off.
  GENEG  3_300_A_G   S2 only; no HPO annotation; its triage reply uses a
                     literal backslash-t as the separator.
"""

import io
import json
import re
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pysam
import pytest
import requests

from RareCollab import (
    DatabaseAgent,
    InSilicoAgent,
    Integration,
    PhenotypeAgent,
    Setup,
)
from RareCollab._lib import _llm

REPO = Path(__file__).resolve().parents[2]
MODEL = "stub-model"
TEMPERATURE = 0.3

V1, V2, V3, V4, V5, V6 = (
    "1_100_C_T",
    "1_200_G_A",
    "2_100_A_C",
    "2_200_T_G",
    "3_100_CAC_C",
    "3_300_A_G",
)

# ---------------------------------------------------------------------------
# The stub llama.cpp server
# ---------------------------------------------------------------------------

SITE_MARKERS = (
    ("db", "You are a clinical genetics assistant."),
    ("insilico", "You are a clinical variant interpretation assistant."),
    ("hpo", "assess how well a candidate gene's known phenotypes match"),
    ("omim", "assess whether this gene's OMIM Clinical Features match"),
    ("lit_tsv", "You are a precise literature triager"),
    ("lit", "You are a genetics literature reviewer"),
)
JSON_SITES = ("db", "insilico", "hpo", "omim", "lit")


def _classify(prompt):
    """Which agent asked, and about what, read off the prompt text alone."""
    for site, marker in SITE_MARKERS:
        if marker in prompt:
            break
    else:
        return "unknown", ""
    if site == "db":
        key = re.search(r"Variant key \(chr_pos_ref_alt\): (\S+)", prompt).group(1)
    elif site in ("lit", "lit_tsv"):
        key = re.search(r"^Gene: (\S+)", prompt, re.M).group(1)
    else:
        key = re.search(r"^- Gene: (\S+)", prompt, re.M).group(1)
    return site, key


def _obj(reasoning, **fields):
    return json.dumps({"Reasoning": reasoning, **fields}, ensure_ascii=False)


def _canned(site, key, prompt):
    """What a competent model would say, judged from the evidence in the prompt."""
    if site == "db":
        block = re.search(r"\n===\n(.*?)\n===\n", prompt, re.S).group(1)
        if "Pathogenic" in block:
            verdict, zyg = "Convincing", "heterozygous"
        elif "Benign" in block:
            verdict, zyg = "Against", "no_information"
        else:
            verdict, zyg = "Neutral", "no_information"
        return json.dumps(
            {"reasoning": "ClinVar ≥ 2 submitters", "conclusion": verdict, "zygosity": zyg}
        )
    if site == "insilico":
        cadd = float(re.search(r"- CADD_worst: (\S+)", prompt).group(1))
        verdict = "Strong" if cadd >= 30 else "Moderate" if cadd >= 20 else "Weak"
        return _obj(f"CADD {cadd} ≥ 30 is damaging", Conclusion=verdict)
    if site == "hpo":
        patient = re.search(r"\(HPO terms\):\*\*\n(.*?)\n\n", prompt, re.S).group(1)
        if key == "GENEA":
            verdict = "Stand-Alone Strong Evidence" if "Seizure" in patient else "Good Fit"
        else:
            verdict = {"GENEE": "Partial Fit"}.get(key, "Not Fit")
        return _obj("Neuromuscular axis: overlap.", Conclusion=verdict)
    if site == "omim":
        verdict = {"GENEA": "Stand-Alone Strong Evidence", "GENEB": "Impossible"}.get(
            key, "Not Fit"
        )
        return _obj("- matches\n- missing", Conclusion=verdict)
    if site == "lit":
        verdict = {"GENEC": "Partial Fit", "GENEG": "Good Fit"}.get(key, "Not Fit")
        cite = " (PMID:111)" if "PMID: 111" in prompt else ""
        return _obj(f"Shared hypotonia{cite}.", Conclusion=verdict)
    # lit_tsv: classify every listed paper, echoing exactly what was offered.
    items = re.findall(r"^- (\d+): (.*)$", prompt.split("\nItems:\n", 1)[1], re.M)
    sep = "\\t" if key == "GENEG" else "\t"
    rows = [f"PMID{sep}Title{sep}Category"]
    for pmid, title in items:
        cat = (
            "basic science"
            if "yeast" in title
            else "review"
            if "review" in title
            else "case report"
        )
        rows.append(f"{pmid}{sep}{title}{sep}{cat}")
    return "\n".join(rows)


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, code, obj):
        raw = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, {"status": "ok"})
        elif self.path == "/v1/models":
            self._send(200, {"object": "list", "data": [{"id": MODEL}]})
        else:
            self._send(404, {})

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self._send(404, {})
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        try:
            text = self.server.stub.answer(body)
        except (
            Exception
        ) as e:  # unrecognised prompt: a real server would not 500, but we must see it
            return self._send(500, {"error": str(e)})
        self._send(200, {"choices": [{"message": {"role": "assistant", "content": text}}]})


class LlamaStub:
    """A llama-server look-alike on an ephemeral port that records every request.

    ``overrides[(site, key)]`` is a list of replies handed out one per request
    for that question before the canned answer takes over; ``None`` in the list
    means "answer normally this time".
    """

    def __init__(self):
        self.requests = []
        self.overrides = {}
        self._lock = threading.Lock()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.server.daemon_threads = True
        self.server.stub = self
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        self.server.shutdown()
        self.server.server_close()

    def answer(self, body):
        prompt = body["messages"][0]["content"]
        site, key = _classify(prompt)
        with self._lock:
            self.requests.append({"site": site, "key": key, "prompt": prompt, "body": body})
            queue = self.overrides.get((site, key))
            forced = queue.pop(0) if queue else None
        if site == "unknown":
            raise ValueError("unrecognised prompt")
        return forced if forced is not None else _canned(site, key, prompt)

    def asked(self, site, key=None):
        return [r for r in self.requests if r["site"] == site and key in (None, r["key"])]


# ---------------------------------------------------------------------------
# The stub NCBI (ClinVar efetch, PubMed efetch, Entrez esearch/efetch)
# ---------------------------------------------------------------------------

CLINVAR = {
    "1001": ("Pathogenic", "Likely pathogenic", "Pathogenic"),
    "1002": ("Benign", "Likely benign"),
}
PUBMED = {
    "111": (
        "GENEC variants cause a neurodevelopmental disorder in two siblings",
        "Biallelic GENEC mutations were found in two siblings with hypotonia.",
    ),
    "222": (
        "A review of the GENEC mutation spectrum",
        "We review every reported GENEC variant and its diagnosis.",
    ),
    "333": ("GENEC1 mutation in a different locus", "GENEC1 is a different gene."),
    "444": ("GENEC variants alter yeast metabolism", "A yeast model of GENEC mutation."),
    "555": (
        "GENEG deficiency: a case report with ataxia",
        "A patient with a GENEG variant presented with ataxia.",
    ),
}
PUBMED_BY_GENE = {"GENEC": ["111", "222", "333", "444"], "GENED": [], "GENEG": ["555"]}


class _Resp:
    status_code = 200

    def __init__(self, text):
        self.text = text

    def raise_for_status(self):
        pass


class FakeNCBI:
    """Patches the network boundary; anything unrecognised fails like no network."""

    def __init__(self, llm_prefix):
        self.llm_prefix = llm_prefix
        self.clinvar_ids = []
        self.pubmed_ids = []
        self.esearch_terms = []

    def install(self, mp):
        real_get = requests.get

        def fake_get(url, params=None, **kw):
            if url.startswith(self.llm_prefix):
                return real_get(url, params=params, **kw)
            if "efetch.fcgi" not in url:
                raise requests.ConnectionError(f"no network: {url}")
            if params["db"] == "clinvar":
                self.clinvar_ids.append(params["id"])
                subs = "".join(
                    f'<ClinicalAssertion ID="SCV{i}"><Classification>'
                    f"<GermlineClassification>{c}</GermlineClassification></Classification>"
                    f'<ClinVarSubmissionID submitter="Lab {i}"/></ClinicalAssertion>'
                    for i, c in enumerate(CLINVAR[params["id"]])
                )
                return _Resp(
                    "<ClinVarResult-set><VariationArchive><ClassifiedRecord><ClinicalAssertionList>"
                    f"{subs}</ClinicalAssertionList></ClassifiedRecord></VariationArchive></ClinVarResult-set>"
                )
            ids = params["id"].split(",")
            self.pubmed_ids.extend(ids)
            arts = "".join(
                f"<PubmedArticle><MedlineCitation><PMID>{i}</PMID><Article>"
                f"<ArticleTitle>ignored</ArticleTitle><Abstract><AbstractText>{PUBMED[i][1]}"
                f"</AbstractText></Abstract></Article></MedlineCitation></PubmedArticle>"
                for i in ids
            )
            return _Resp(f"<PubmedArticleSet>{arts}</PubmedArticleSet>")

        def esearch(db, term, retmax, sort):
            self.esearch_terms.append(term)
            gene = re.search(r'"(\w+)"\[Title/Abstract\]', term).group(1)
            ids = "".join(f"<Id>{i}</Id>" for i in PUBMED_BY_GENE.get(gene, []))
            return io.BytesIO(
                (
                    '<?xml version="1.0" encoding="UTF-8" ?>\n'
                    '<!DOCTYPE eSearchResult PUBLIC "-//NLM//DTD esearch 20060628//EN" '
                    '"https://eutils.ncbi.nlm.nih.gov/eutils/dtd/20060628/esearch.dtd">\n'
                    f"<eSearchResult><Count>{len(PUBMED_BY_GENE.get(gene, []))}</Count>"
                    f"<RetMax>400</RetMax><RetStart>0</RetStart><IdList>{ids}</IdList>"
                    "<TranslationSet></TranslationSet><QueryTranslation>q</QueryTranslation>"
                    "</eSearchResult>"
                ).encode()
            )

        def efetch(db, id, rettype, retmode):
            return io.StringIO(
                "\n\n".join(
                    f"PMID- {i}\nTI  - {PUBMED[i][0]}\nAB  - {PUBMED[i][1]}" for i in id.split(",")
                )
                + "\n"
            )

        mp.setattr(requests, "get", fake_get)
        mp.setattr(PhenotypeAgent.Entrez, "esearch", esearch)
        mp.setattr(PhenotypeAgent.Entrez, "efetch", efetch)


# ---------------------------------------------------------------------------
# Synthetic inputs, in the layout DiagnosticEngine.Candidates leaves behind
# ---------------------------------------------------------------------------

OBO = """format-version: 1.2
ontology: hp

[Term]
id: HP:0000001
name: All

[Term]
id: HP:0001250
name: Seizure
is_a: HP:0000001

[Term]
id: HP:0001263
name: Global developmental delay
is_a: HP:0000001

[Term]
id: HP:0001252
name: Hypotonia
is_a: HP:0000001
"""

HPO_GENES = """gene_symbol\thpo_id\thpo_name\tfrequency
GENEA\tHP:0001250\tSeizure\tHP:0040281
GENEA\tHP:0001252\tHypotonia\t-
GENEB\tHP:0001252\tHypotonia\t1/2
GENEB\tHP:0001252\tHypotonia\t0/2
GENEE\tHP:0001263\tGlobal developmental delay\t50%
"""

OMIM = (
    "gene_symbol\tPhenotypes\tClinical Features\n"
    "GENEA\tEpileptic encephalopathy\tSeizures in infancy.\\n\\nGlobal developmental delay.\n"
    "GENEA\tOrphan entry\t\n"
    "GENEB\tMyopathy\tHypotonia is invariably present.\n"
).replace("\\n", "\n")


def _cand(sample, var, gene, hgvsc, hgvsp, de_rank, in_rank, *, tx="T1", **kw):
    chrom, pos, *_ = var.split("_")
    row = {
        "varId": var,
        "identifier": sample,
        "geneSymbol": gene,
        "dominant": 1,
        "recessive": 0,
        "zyg": 0,
        "HGVSc": f"ENST0000000{tx[1]}.1:{hgvsc}",
        "cons_frameshift_variant": 0,
        "transcript_id": f"ENST0000000{tx[1]}",
        "HGVSc_core": hgvsc,
        "HGVSp": hgvsp,
        "Diagnostic_Engine_Rank": de_rank,
        "rank_InSilico": in_rank,
        "rank_Database": de_rank,
        "rank_Genetics": de_rank,
        "Chromosome": f"chr{chrom}",
        "Pos": int(pos),
        "evidence_rules": "Strong DNA Evidence",
        "Outrider_zScore": np.nan,
        "Fraser_GenePvalue": np.nan,
        "Fraser_pvaluesBetaBinomial_jaccard": np.nan,
        "ASE_PVAL": np.nan,
    }
    row.update(kw)
    return row


def _feat(sample, var, gene, hgvsc, hgvsp, cadd, *, sift=0.5, fathmm=0.1, donor=0, splice=np.nan):
    return {
        "varId": var,
        "identifier": sample,
        "geneSymbol": gene,
        "HGVSc": hgvsc,
        "HGVSp": hgvsp,
        "CADD_phred": cadd,
        "CADD_PHRED": cadd,
        "DANN_score": 0.5,
        "REVEL_score": 0.4,
        "fathmm_MKL_coding_score": 0.4,
        "Polyphen2_HDIV_score": 0.5,
        "Polyphen2_HVAR_score": 0.5,
        "SIFT_score": sift,
        "FATHMM_score": fathmm,
        "M_CAP_score": 0.03,
        "MutationAssessor_score": 2.0,
        "spliceAImax": splice,
        "GERPpp_RS": 3.0,
        "LRT_Omega": 0.2,
        "LRT_score": 0.1,
        "phyloP100way_vertebrate": 1.5,
        "cons_splice_acceptor_variant": 0,
        "cons_splice_donor_variant": donor,
    }


def build_inputs(root):
    root.mkdir(parents=True, exist_ok=True)
    (root / "hp.obo").write_text(OBO)
    (root / "hpo_genes.tsv").write_text(HPO_GENES)
    (root / "omim_disease.tsv").write_text(OMIM)
    pd.DataFrame({"varId": [V1, V2, "9_999_A_T"], "VariationID": [1001, 1002, 1999]}).to_feather(
        root / "clinvar.feather"
    )

    rng = np.random.default_rng(7)
    fa = root / "ref.fa"
    with fa.open("w") as fh:
        for name in ("chr1", "chr2", "chr3"):
            seq = "".join(rng.choice(list("ACGT"), 400))
            if name == "chr3":
                seq = seq[:60] + "CA" * 20 + seq[100:]
            fh.write(f">{name}\n{seq}\n")
    pysam.faidx(str(fa))

    s1_cand = [
        _cand("S1", V4, "GENED", "c.200T>G", "p.Leu67Arg", 1, 4, dominant=0, recessive=1, zyg=1),
        _cand("S1", V2, "GENEB", "c.200G>A", "p.Gly67Asp", 2, 2),
        _cand("S1", V1, "GENEA", "c.100C>T", "p.Arg34Cys", 3, 1),
        _cand("S1", V1, "GENEA", "c.100C>T", "p.Arg34Cys", 3, 1, tx="T2"),
        _cand("S1", V3, "GENEC", "c.100A>C", "p.Lys34Gln", 4, 3),
        _cand("S1", V5, "GENEE", "c.100del", "p.Ala34fs", 5, 150),
    ]
    s2_cand = [
        _cand("S2", V3, "GENEC", "c.100A>C", "p.Lys34Gln", 1, 2),
        _cand("S2", V1, "GENEA", "c.100C>T", "p.Arg34Cys", 2, 1),
        _cand("S2", V6, "GENEG", "c.300A>G", "p.Met100Val", 3, 3),
    ]
    s1_feat = [
        _feat("S1", V1, "GENEA", "c.100C>T", "p.Arg34Cys", 12.0, sift=0.4),
        _feat("S1", V1, "GENEA", "c.100C>T", "p.Arg34Cys", 35.0, sift=0.001, fathmm=-2.0),
        _feat("S1", V2, "GENEB", "c.200G>A", "p.Gly67Asp", 22.0, donor=1, splice=0.6),
        _feat("S1", V3, "GENEC", "c.100A>C", "p.Lys34Gln", 5.0),
        _feat("S1", V4, "GENED", "c.200T>G", "p.Leu67Arg", 8.0),
        _feat("S1", V5, "GENEE", "c.100del", "p.Ala34fs", 40.0),
    ]
    s2_feat = [
        _feat("S2", V1, "GENEA", "c.100C>T", "p.Arg34Cys", 35.0),
        _feat("S2", V3, "GENEC", "c.100A>C", "p.Lys34Gln", 5.0),
        _feat("S2", V6, "GENEG", "c.300A>G", "p.Met100Val", 25.0),
    ]
    (root / "S1.hpo.txt").write_text("HP:0001250\nHP:0001263\n")
    (root / "S2.hpo.txt").write_text("HP:0001252\nHP:9999999\n")
    rows = []
    for sid, cand, feat, sex in (
        ("S1", s1_cand, s1_feat, "female"),
        ("S2", s2_cand, s2_feat, "male"),
    ):
        cp, fp = root / f"{sid}.candidates.feather", root / f"{sid}.vartogene.feather"
        pd.DataFrame(cand).to_feather(cp)
        pd.DataFrame(feat).to_feather(fp)
        rows.append(
            {
                "sampleID": sid,
                "sex": sex,
                "candidates_path": str(cp),
                "vartogene_feather_path": str(fp),
                "hpo_path": str(root / f"{sid}.hpo.txt"),
            }
        )
    refs = SimpleNamespace(
        rarecollab=SimpleNamespace(
            clinvar_feather=root / "clinvar.feather",
            hpo_lib=root / "hp.obo",
            hpo_genes=root / "hpo_genes.tsv",
            omim_disease=root / "omim_disease.tsv",
        )
    )
    return SimpleNamespace(
        sheet=pd.DataFrame(rows), refs=refs, fasta=SimpleNamespace(fasta=fa), root=root
    )


def _cfg(stub):
    return {
        "model_name": MODEL,
        "base_url": stub.url,
        "temperature": TEMPERATURE,
        "num_parallel": 2,
    }


def run_pipeline(work, inputs, cfg):
    """README Steps 3-6 in order; returns the samplesheet Review hands back."""
    sheet = DatabaseAgent.RunAgent(inputs.sheet, work, inputs.refs, cfg)
    sheet = InSilicoAgent.RunAgent(sheet, work, cfg)
    sheet = PhenotypeAgent.Preprocessing(sheet, work, inputs.refs)
    PhenotypeAgent.RunAgent_HPO(sheet, work, cfg)
    PhenotypeAgent.RunAgent_OMIM(sheet, work, cfg)
    PhenotypeAgent.RunAgent_Literature(sheet, work, cfg)
    return Integration.Review(sheet, work, inputs.fasta, work / "integrated")


class Run:
    def __init__(self, work, stub, ncbi, sheet):
        self.work, self.stub, self.ncbi, self.sheet = work, stub, ncbi, sheet
        self.reports = work / "integrated"

    def report(self, sample):
        return pd.read_csv(self.reports / f"{sample}.csv")

    def row(self, sample, var):
        df = self.report(sample)
        return df[df["varId"] == var].iloc[0]

    def agent_json(self, *parts):
        return json.loads(Path(self.work, "Agents", *parts).read_text())


def _execute(root, inputs, overrides=None):
    work = root / "work"
    stub = LlamaStub().start()
    stub.overrides = {k: list(v) for k, v in (overrides or {}).items()}
    with pytest.MonkeyPatch.context() as mp:
        for var in ("RARECOLLAB_LLM_RECORD", "RARECOLLAB_LLM_REPLAY"):
            mp.delenv(var, raising=False)
        ncbi = FakeNCBI(stub.url)
        ncbi.install(mp)
        try:
            sheet = run_pipeline(work, inputs, _cfg(stub))
        finally:
            stub.stop()
    return Run(work, stub, ncbi, sheet)


@pytest.fixture(autouse=True)
def _clean_llm_env(monkeypatch):
    monkeypatch.delenv("RARECOLLAB_LLM_RECORD", raising=False)
    monkeypatch.delenv("RARECOLLAB_LLM_REPLAY", raising=False)
    _llm._reset_replay()


@pytest.fixture(scope="module")
def inputs(tmp_path_factory):
    return build_inputs(tmp_path_factory.mktemp("inputs"))


@pytest.fixture(scope="module")
def baseline(inputs, tmp_path_factory):
    return _execute(tmp_path_factory.mktemp("baseline"), inputs)


# Failures injected into one run. Each key is one question put to the model.
BAD = "I'm sorry, I cannot assess this variant."
CHAOS = {
    # one-shot sites: a reply that is not JSON is lost, a JSON missing keys gets defaults
    ("db", V2): [BAD],
    ("db", V1): ['{"conclusion": "Supporting"}'],
    ("insilico", "GENEB"): [BAD],
    ("insilico", "GENEC"): ['{"Reasoning": "no verdict given"}'],
    # three-try sites
    ("hpo", "GENEB"): [BAD, BAD, '{"Reasoning":"recovered","Conclusion":"Partial Fit"}'],
    ("hpo", "GENEE"): [BAD] * 9,
    ("omim", "GENEB"): [BAD, None],
    ("omim", "GENEA"): [BAD] * 6,
    ("lit", "GENEG"): [BAD, None],
    # TSV site: unterminated quote is a parse error pandas raises
    ("lit_tsv", "GENEG"): ['PMID\tTitle\tCategory\n555\t"unterminated\tcase report', None],
    ("lit_tsv", "GENEC"): ['PMID\tTitle\tCategory\n111\t"unterminated\tcase report'] * 9,
}


@pytest.fixture(scope="module")
def chaos(inputs, tmp_path_factory):
    return _execute(tmp_path_factory.mktemp("chaos"), inputs, CHAOS)


# ---------------------------------------------------------------------------
# The stub itself must be a believable llama-server
# ---------------------------------------------------------------------------


def test_stub_passes_the_real_server_health_check():
    stub = LlamaStub().start()
    try:
        assert Setup.CheckLLMServer(stub.url, MODEL) == [MODEL]
        with pytest.raises(RuntimeError):
            Setup.CheckLLMServer(stub.url, "some-other-model")
    finally:
        stub.stop()
    with pytest.raises(RuntimeError):
        Setup.CheckLLMServer(stub.url, MODEL, timeout=1)


# ---------------------------------------------------------------------------
# Baseline: everything answers correctly
# ---------------------------------------------------------------------------


def test_ranked_reports_exist_and_strongest_variant_ranks_first(baseline):
    for sample in ("S1", "S2"):
        df = baseline.report(sample)
        assert df.iloc[0]["varId"] == V1
        assert df.iloc[0]["Tier"] == 1
        # Without the agents the Diagnostic Engine would have put V1 elsewhere.
        assert df.iloc[0]["Diagnostic_Engine_Rank"] > df["Diagnostic_Engine_Rank"].min()
    manifest = pd.read_csv(baseline.reports / "RareCollabViewerInput.csv")
    assert sorted(manifest["patient_id"]) == ["S1", "S2"]
    assert all(Path(p).is_file() for p in manifest["output_path"])
    returned = baseline.sheet.set_index("sampleID")["integration_report_path"]
    assert Path(returned["S1"]) == baseline.reports / "S1.csv"


def test_tiers_follow_the_agents_evidence(baseline):
    tier = {v: baseline.row("S1", v)["Tier"] for v in (V1, V2, V3, V4, V5)}
    assert tier == {V1: 1, V2: 2, V3: 1, V4: 3, V5: 2}
    assert baseline.row("S1", V2)["OMIM_Conclusion"] == "Impossible"
    assert bool(baseline.row("S1", V5)["has_repeat_motif"])
    df = baseline.report("S1")
    assert (
        list(df.drop_duplicates("varId")["varId"])[-1] == V4
    )  # tier 3 sinks last despite DE rank 1
    # Tier 1 is ordered by the Copeland vote, which only exists for tier 1.
    tier1 = df[df["Tier"] == 1].drop_duplicates("varId")
    assert tier1["PairWiseScore"].is_monotonic_decreasing
    assert df[df["Tier"] == 2]["PairWiseScore"].isna().all()


def test_each_agent_verdict_reaches_the_report(baseline):
    r = baseline.row("S1", V1)
    assert (r["Database_Conclusion"], r["Database_Zygosity"]) == ("Convincing", "heterozygous")
    assert r["Insilico_Conclusion"] == "Strong"
    assert r["HPO_Conclusion"] == r["OMIM_Conclusion"] == "Stand-Alone Strong Evidence"
    assert r["Literature_Conclusion"] == "Not Searched"  # GENEA is HPO-annotated
    assert baseline.row("S1", V2)["Database_Conclusion"] == "Against"
    # Same gene, different patient: only S1 has seizures, so only S1 is "strong".
    assert baseline.row("S2", V1)["HPO_Conclusion"] == "Good Fit"
    assert baseline.row("S2", V3)["Literature_Conclusion"] == "Partial Fit"
    assert "(PMID:111)" in baseline.row("S2", V3)["Literature_Reasoning"]
    assert baseline.row("S2", V6)["Literature_Conclusion"] == "Good Fit"


def test_absence_of_evidence_is_named_not_blank(baseline):
    assert baseline.row("S1", V3)["Database_Conclusion"] == "No ClinVar Record"
    assert baseline.row("S1", V5)["Insilico_Conclusion"] == "Not Evaluated"  # rank 150 > 100
    assert baseline.row("S1", V1)["Literature_Conclusion"] == "Not Searched"
    assert baseline.row("S1", V4)["Literature_Conclusion"] == "No Information"  # PubMed empty
    assert baseline.row("S1", V5)["OMIM_Conclusion"] == "No Information"
    assert baseline.row("S1", V1)["RNA_GeneLevel_Conclusion"] == "Not Provided"


def test_viewer_manifest_carries_each_patients_terms(baseline):
    m = pd.read_csv(baseline.reports / "RareCollabViewerInput.csv").set_index("patient_id")
    assert m.loc["S1", "hpo_terms"] == "HP:0001250|Seizure; HP:0001263|Global developmental delay"
    assert m.loc["S2", "hpo_terms"] == "HP:0001252|Hypotonia"  # the unknown id is dropped
    assert m.loc["S2", "sex"] == "male"


def test_agents_write_the_files_review_reads(baseline):
    v1 = baseline.agent_json("Database", "AgentEvaluation", "json", f"{V1}.json")
    assert v1["conclusion"] == "Convincing"
    assert not Path(baseline.work, "Agents/Database/AgentEvaluation/json", f"{V3}.json").exists()
    prompt = Path(baseline.work, "Agents/Database/AgentEvaluation/Prompt", f"{V1}.txt").read_text()
    assert V1 in prompt and "Lab 0" in prompt  # the NCBI submissions were rendered into it
    assert Path(baseline.row("S1", V1)["Database_Prompt_Path"]).read_text() == prompt
    hpo = baseline.agent_json("Phenotype", "AgentEvaluation", "HPO_Agent", "S1", "GENEA.json")
    assert hpo["Conclusion"] == "Stand-Alone Strong Evidence"
    assert (
        baseline.work / "Agents/Phenotype/AgentEvaluation/HPO_Agent/S1/GENEA.txt"
    ).read_text() == (f"{hpo['Reasoning']}\nConclusion: Stand-Alone Strong Evidence\n")


def test_ncbi_is_asked_once_per_variant_and_gene(baseline):
    # V1 is in both patients' candidates, V3 is not in ClinVar, 9_999_A_T is nobody's candidate.
    assert sorted(baseline.ncbi.clinvar_ids) == ["1001", "1002"]
    searched = sorted(re.search(r'"(\w+)"', t).group(1) for t in baseline.ncbi.esearch_terms)
    assert searched == ["GENEC", "GENED", "GENEG"]  # HPO-annotated genes are never searched
    # Only relevant papers' abstracts are fetched: 333 fails the gene-name boundary, 444 is basic science.
    assert sorted(baseline.ncbi.pubmed_ids) == ["111", "222", "555"]


def test_every_question_is_put_to_the_model_exactly_once(baseline):
    n = lambda site, key=None: len(baseline.stub.asked(site, key))  # noqa: E731
    assert n("unknown") == 0
    assert n("db") == 2 and n("db", V1) == 1  # shared across patients
    assert n("insilico") == 7  # S1: 4 variants within rank 100, S2: 3
    assert n("insilico", "GENEE") == 0
    assert n("hpo") == 5 + 3
    assert n("omim") == 3  # GENEA x2 patients, GENEB; other genes have no OMIM entry
    assert n("lit_tsv") == 2  # GENEC and GENEG once each, not once per patient
    assert n("lit") == 3  # GENEC x2, GENEG; GENED has no abstract


def test_json_mode_reaches_the_server(baseline):
    for r in baseline.stub.requests:
        b = r["body"]
        assert b["model"] == MODEL and b["temperature"] == TEMPERATURE and b["stream"] is False
        assert b["messages"] == [{"role": "user", "content": r["prompt"]}]
        if r["site"] in JSON_SITES:
            assert b["response_format"] == {"type": "json_object"}, r["site"]
        else:
            assert r["site"] == "lit_tsv" and "response_format" not in b
    assert {r["site"] for r in baseline.stub.requests} == {*JSON_SITES, "lit_tsv"}


def test_patient_and_variant_evidence_reaches_the_prompts(baseline):
    s = baseline.stub
    (db,) = [r for r in s.asked("db", V1)]
    assert "Likely pathogenic" in db["prompt"] and "c.100C>T" in db["prompt"]
    s1 = [r for r in s.asked("insilico", "GENEA") if "- SIFT_score: 0.001" in r["prompt"]]
    assert len(s1) == 1  # only S1 has the two-transcript rows for V1
    # Worst case across the two transcript rows: max CADD, min SIFT, and the negative FATHMM direction.
    assert "- CADD_phred: 35.00" in s1[0]["prompt"] and "- CADD_worst: 35.00" in s1[0]["prompt"]
    assert "more negative = more damaging" in s1[0]["prompt"]
    assert "spliceAImax" not in s1[0]["prompt"]
    assert "- spliceAImax: 0.6" in s.asked("insilico", "GENEB")[0]["prompt"]  # splice consequence
    hpo = [r["prompt"] for r in s.asked("hpo", "GENEA")]
    seizure = [p for p in hpo if "Seizure, Global developmental delay" in p]
    hypotonia = [p for p in hpo if "\nHypotonia\n" in p]
    assert len(seizure) == len(hypotonia) == 1
    assert "Seizure (Very frequent)" in seizure[0]  # HPO frequency term decoded
    assert "Hypotonia (Frequency not specified)" in seizure[0]
    assert "HP:9999999" not in hypotonia[0]
    geneb = s.asked("hpo", "GENEB")[0]["prompt"]
    assert "Hypotonia (Occasional)" in geneb  # 1/4 across two annotations
    omim = s.asked("omim", "GENEA")[0]["prompt"]
    assert "GENEA causes Epileptic encephalopathy." in omim and "Seizures in infancy." in omim
    assert "Orphan entry" not in omim  # no clinical features, so not offered
    triage = s.asked("lit_tsv", "GENEC")[0]["prompt"]
    assert (
        "- 111:" in triage and "- 222:" in triage and "- 444:" in triage and "- 333:" not in triage
    )
    prompts = [r["prompt"] for r in s.asked("lit", "GENEC")]
    (s1_lit,) = [p for p in prompts if "Seizure, Global developmental delay" in p]
    (s2_lit,) = [p for p in prompts if "Seizure" not in p]
    assert "Hypotonia" in s2_lit  # each patient's own terms, by name
    for lit in (s1_lit, s2_lit):
        assert "Biallelic GENEC mutations were found" in lit  # abstract from PubMed
        assert "GENEC variants cause a neurodevelopmental disorder" in lit  # title from triage
        assert "PMID: 111" in lit and "PMID: 222" in lit
        assert "PMID: 333" not in lit and "PMID: 444" not in lit and "PMID: 555" not in lit


# ---------------------------------------------------------------------------
# Malformed and prose replies, one site contract at a time
# ---------------------------------------------------------------------------


def test_chaos_run_still_ranks_the_strong_variant_first(chaos):
    for sample in ("S1", "S2"):
        assert chaos.report(sample).iloc[0]["varId"] == V1
    assert chaos.row("S1", V1)["Tier"] == 1


def test_database_reply_is_taken_or_lost_never_retried(chaos):
    assert len(chaos.stub.asked("db", V2)) == 1
    assert not Path(chaos.work, "Agents/Database/AgentEvaluation/json", f"{V2}.json").exists()
    assert chaos.row("S1", V2)["Database_Conclusion"] == "Evaluation Failed"
    # Valid JSON with keys missing is filled with conservative defaults and stored.
    assert len(chaos.stub.asked("db", V1)) == 1
    stored = chaos.agent_json("Database", "AgentEvaluation", "json", f"{V1}.json")
    assert stored == {
        "conclusion": "Supporting",
        "reasoning": "parse_error",
        "zygosity": "no information",
    }
    r = chaos.row("S1", V1)
    assert (r["Database_Conclusion"], r["Database_Zygosity"]) == ("Supporting", "no information")


def test_insilico_reply_is_taken_or_lost_never_retried(chaos):
    assert len(chaos.stub.asked("insilico", "GENEB")) == 1
    assert chaos.row("S1", V2)["Insilico_Conclusion"] == "Evaluation Failed"
    assert len(chaos.stub.asked("insilico", "GENEC")) == 2  # one per patient, no retry
    stored = chaos.agent_json("InSilico", "AgentEvaluation", "S1", f"{V3}.json")
    assert stored == {"Reasoning": "no verdict given", "Conclusion": "Weak"}
    assert chaos.row("S1", V3)["Insilico_Conclusion"] == "Weak"


def test_hpo_retries_up_to_three_times_then_gives_up(chaos):
    assert len(chaos.stub.asked("hpo", "GENEB")) == 3
    recovered = chaos.row("S1", V2)
    assert (
        recovered["HPO_Conclusion"] == "Partial Fit" and recovered["HPO_Reasoning"] == "recovered"
    )
    assert len(chaos.stub.asked("hpo", "GENEE")) == 3
    assert not Path(chaos.work, "Agents/Phenotype/AgentEvaluation/HPO_Agent/S1/GENEE.json").exists()
    assert chaos.row("S1", V5)["HPO_Conclusion"] == "Evaluation Failed"


def test_omim_retries_up_to_three_times_then_gives_up(chaos):
    assert len(chaos.stub.asked("omim", "GENEB")) == 2  # prose, then the canned answer
    assert chaos.row("S1", V2)["OMIM_Conclusion"] == "Impossible"
    assert len(chaos.stub.asked("omim", "GENEA")) == 6  # 3 tries for each of the 2 patients
    assert not list(
        Path(chaos.work, "Agents/Phenotype/AgentEvaluation/OMIM_Agent").glob("*/GENEA.json")
    )
    # An OMIM failure is indistinguishable from "no OMIM entry" by design; it must not abort Review.
    assert chaos.row("S1", V1)["OMIM_Conclusion"] == "No Information"


def test_literature_json_site_retries(chaos):
    assert len(chaos.stub.asked("lit", "GENEG")) == 2
    assert chaos.row("S2", V6)["Literature_Conclusion"] == "Good Fit"


def test_literature_tsv_site_retries_parse_errors_and_gives_up_after_three(chaos):
    recovered = chaos.stub.asked("lit_tsv", "GENEG")
    assert len(recovered) == 2 and all("response_format" not in r["body"] for r in recovered)
    assert (chaos.work / "Agents/Phenotype/GeneAbstract/GENEG.json").exists()
    failed = chaos.stub.asked("lit_tsv", "GENEC")
    assert len(failed) == 3 and all("response_format" not in r["body"] for r in failed)
    assert not (chaos.work / "Agents/Phenotype/GeneAbstract/GENEC.json").exists()
    assert not (chaos.work / "Agents/Phenotype/GeneLiterature/GENEC.tsv").exists()
    assert chaos.stub.asked("lit", "GENEC") == []
    assert chaos.row("S1", V3)["Literature_Conclusion"] == "No Information"


# ---------------------------------------------------------------------------
# Replies that parse but break the retry promise (found by this suite)
# ---------------------------------------------------------------------------


def _phenotype_only(root, inputs, stub, which):
    """Preprocessing plus one phenotype agent, for patient S1 only."""
    work = root / "work"
    sheet = inputs.sheet[inputs.sheet["sampleID"] == "S1"].reset_index(drop=True)
    sheet = PhenotypeAgent.Preprocessing(sheet, work, inputs.refs)
    with pytest.MonkeyPatch.context() as mp:
        FakeNCBI(stub.url).install(mp)
        getattr(PhenotypeAgent, which)(sheet, work, _cfg(stub))
    return work


@pytest.mark.parametrize(
    ("which", "site", "gene", "out"),
    [
        ("RunAgent_HPO", "hpo", "GENEA", "AgentEvaluation/HPO_Agent/S1/GENEA.json"),
        ("RunAgent_OMIM", "omim", "GENEA", "AgentEvaluation/OMIM_Agent/S1/GENEA.json"),
        ("RunAgent_Literature", "lit", "GENEC", "AgentEvaluation/Literature_Agent/S1/GENEC.json"),
    ],
)
@pytest.mark.parametrize("reply", ['["not", "an", "object"]', '"just text"', "null"])
def test_json_sites_retry_when_reply_is_json_but_not_an_object(
    inputs, tmp_path, which, site, gene, out, reply
):
    stub = LlamaStub().start()
    stub.overrides[(site, gene)] = [reply, None]
    try:
        work = _phenotype_only(tmp_path, inputs, stub, which)
    finally:
        stub.stop()
    assert len(stub.asked(site, gene)) == 2
    assert (work / "Agents/Phenotype" / out).exists()


@pytest.mark.parametrize(
    "prose",
    ["I could not find items.\nPlease provide more context.", "I cannot comply with this request."],
    ids=["multi-line", "single-line"],
)
def test_literature_triage_retries_prose_that_is_not_a_table(inputs, tmp_path, prose):
    stub = LlamaStub().start()
    stub.overrides[("lit_tsv", "GENEC")] = [prose, None]
    try:
        work = _phenotype_only(tmp_path, inputs, stub, "RunAgent_Literature")
    finally:
        stub.stop()
    assert len(stub.asked("lit_tsv", "GENEC")) == 2
    assert (work / "Agents/Phenotype/GeneAbstract/GENEC.json").exists()
    cached = pd.read_csv(work / "Agents/Phenotype/GeneLiterature/GENEC.tsv", dtype=str)
    assert {"PMID", "Category"} <= set(cached.columns) and len(cached) == 3


# ---------------------------------------------------------------------------
# Record, stop the server, replay into a fresh work dir
# ---------------------------------------------------------------------------


def _tree(root):
    return {p.relative_to(root) for p in root.rglob("*") if p.is_file()}


def _snapshot(root):
    """Every file under root; text with the tree's own absolute path made neutral."""
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            raw = p.read_bytes()
            try:
                raw = raw.decode().replace(str(root), "<ROOT>").encode()
            except UnicodeDecodeError:
                pass
            out[str(p.relative_to(root))] = raw
    return out


def _compare_runs(a, b):
    res = subprocess.run(
        [sys.executable, str(REPO / "scripts/compare_runs.py"), str(a), str(b)],
        capture_output=True,
        text=True,
    )
    reported = [
        ln for ln in res.stdout.splitlines() if ln.startswith(("DIFF", "LLM_DIFF", "ONLY_IN"))
    ]
    return res.returncode, reported


def test_replay_without_a_server_reproduces_the_run(inputs, tmp_path, monkeypatch):
    recorded, replayed, recordings = (
        tmp_path / "work_rec",
        tmp_path / "work_replay",
        tmp_path / "rec",
    )

    # 1. Record against the live stub.
    stub = LlamaStub().start()
    cfg = _cfg(stub)
    FakeNCBI(stub.url).install(monkeypatch)
    monkeypatch.setenv("RARECOLLAB_LLM_RECORD", str(recordings))
    run_pipeline(recorded, inputs, cfg)
    stub.stop()
    served = len(stub.requests)
    assert served > 0
    lines = [
        json.loads(ln) for f in recordings.glob("*.jsonl") for ln in f.read_text().splitlines()
    ]
    assert len(lines) == served  # every response was kept
    assert {m["json_mode"] for m in lines if "literature triager" in m["prompt"]} == {False}
    assert {m["json_mode"] for m in lines if "literature triager" not in m["prompt"]} == {True}

    # 2. Replay into a fresh work dir with the server gone: any HTTP attempt is refused.
    monkeypatch.delenv("RARECOLLAB_LLM_RECORD")
    monkeypatch.setenv("RARECOLLAB_LLM_REPLAY", str(recordings))
    _llm._reset_replay()
    run_pipeline(replayed, inputs, cfg)
    assert len(stub.requests) == served
    with pytest.raises(requests.ConnectionError):
        requests.get(f"{stub.url}/health", timeout=1)

    # 3. Identical outputs, LLM-derived ones included.
    before, after = _snapshot(recorded), _snapshot(replayed)
    assert before.keys() == after.keys() and len(before) > 50
    assert [name for name in before if before[name] != after[name]] == []
    # compare_runs exits 0 for LLM-derived files whatever they hold, so its exit code
    # proves nothing here; what proves it is that it reports no LLM_DIFF / DIFF / ONLY_IN line.
    assert _compare_runs(recorded, replayed) == (0, [])

    # Control: the comparison does notice a changed LLM answer, yet still exits 0.
    target = replayed / "Agents/InSilico/AgentEvaluation/S1" / f"{V1}.json"
    target.write_text(json.dumps({"Reasoning": "x", "Conclusion": "Weak"}))
    code, reported = _compare_runs(recorded, replayed)
    assert code == 0 and reported == [f"LLM_DIFF Agents/InSilico/AgentEvaluation/S1/{V1}.json"]
