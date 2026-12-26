"""pr.stats.jaccard."""

import pytest

import pyranges1 as pr


def _interval(strand: str) -> pr.PyRanges:
    return pr.PyRanges({"Chromosome": ["chr1"], "Start": [0], "End": [10], "Strand": [strand]})


@pytest.mark.parametrize(
    ("strand_behavior", "same_strand", "other_strand"),
    [("auto", 1, 0), ("same", 1, 0), ("opposite", 0, 1), ("ignore", 1, 1)],
)
def test_jaccard_strand_behavior(strand_behavior: str, same_strand: int, other_strand: int) -> None:
    """The intersection was always computed with strand_behavior="auto"."""
    plus, minus = _interval("+"), _interval("-")

    assert pr.stats.jaccard(plus, plus, strand_behavior=strand_behavior) == same_strand
    assert pr.stats.jaccard(plus, minus, strand_behavior=strand_behavior) == other_strand
