import pytest

import pyranges1 as pr


def test_mcc_use_strand_scores_each_strand() -> None:
    a = pr.PyRanges({"Chromosome": ["c1", "c1"], "Start": [0, 50], "End": [10, 60], "Strand": ["+", "-"]})
    b = pr.PyRanges({"Chromosome": ["c1", "c1"], "Start": [5, 50], "End": [15, 55], "Strand": ["+", "-"]})
    result = pr.stats.mcc([a, b], labels=["a", "b"], genome={"c1": 100}, use_strand=True)

    rows = result.set_index(["T", "F", "Strand"])
    # Plus strand: a covers [0, 10), b covers [5, 15) of 100 bases.
    assert rows.loc[("a", "b", "+"), ["TP", "FP", "TN", "FN"]].tolist() == [5, 5, 85, 5]
    assert rows.loc[("a", "b", "+"), "MCC"] == pytest.approx((5 * 85 - 5 * 5) / (10 * 10 * 90 * 90) ** 0.5)
    # Minus strand: a covers [50, 60), b covers [50, 55).
    assert rows.loc[("a", "b", "-"), ["TP", "FP", "TN", "FN"]].tolist() == [5, 0, 90, 5]
    assert rows.loc[("a", "b", "-"), "MCC"] == pytest.approx((5 * 90 - 0 * 5) / (5 * 10 * 95 * 90) ** 0.5)
    assert rows.loc[("a", "a", "+"), ["TP", "FP", "TN", "FN"]].tolist() == [10, 0, 90, 0]
    assert rows.loc[("b", "b", "-"), ["TP", "FP", "TN", "FN"]].tolist() == [5, 0, 95, 0]
