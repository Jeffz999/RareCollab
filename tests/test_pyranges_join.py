import pandas as pd

from RareCollab.DiagnosticEngine import _fraser_variant_hits


def test_fraser_variant_hits_half_open_overlap():
    data = pd.DataFrame(
        {
            "Chromosome": ["chr1"] * 3,
            "Start": [100, 200, 300],
            "End": [101, 201, 301],
            "varId": ["point1", "point2", "point3"],
        }
    )
    # FRASER ends are inclusive; the helper adds 1, giving [90,110), [150,250), [400,500).
    splicing = pd.DataFrame(
        {
            "seqnames": ["chr1"] * 3,
            "start": [90, 150, 400],
            "end": [109, 249, 499],
            "Fraser_pvaluesBetaBinomial_jaccard": [0.01, 0.02, 0.03],
            "strand": ["+", "-", "+"],
            "hgnc_symbol": ["A", "B", "C"],
            "geneSymbol": ["A", "B", "C"],
        }
    )

    hits = _fraser_variant_hits(data, splicing).sort_values("varId").reset_index(drop=True)

    assert type(hits) is pd.DataFrame
    assert hits["varId"].tolist() == ["point1", "point2"]
    assert hits["Fraser_junction_start"].tolist() == [90, 150]
    assert hits["Fraser_junction_end"].tolist() == [110, 250]
    assert hits["Fraser_pvaluesBetaBinomial_jaccard"].tolist() == [0.01, 0.02]


def test_fraser_variant_hits_keeps_min_pvalue_per_point():
    data = pd.DataFrame({"Chromosome": ["chr1"], "Start": [100], "End": [101], "varId": ["a"]})
    splicing = pd.DataFrame(
        {
            "seqnames": ["chr1", "chr1", "chr2"],
            "start": [90, 95, 90],
            "end": [109, 199, 109],
            "Fraser_pvaluesBetaBinomial_jaccard": [0.5, 0.1, 0.001],
            "strand": ["+", "+", "+"],
            "hgnc_symbol": ["A", "B", "C"],
            "geneSymbol": ["A", "B", "C"],
        }
    )
    hits = _fraser_variant_hits(data, splicing)
    assert hits["varId"].tolist() == ["a"]
    assert hits["Fraser_pvaluesBetaBinomial_jaccard"].tolist() == [0.1]
    assert hits["Fraser_junction_start"].tolist() == [95]
