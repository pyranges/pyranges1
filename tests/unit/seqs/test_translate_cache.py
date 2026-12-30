import pytest

import pyranges1 as pr
from pyranges1.ext.seqs import GENETIC_CODES


@pytest.fixture(autouse=True)
def _clear_kmer_memory():
    pr.seqs.clear_kmer_memory()
    yield
    pr.seqs.clear_kmer_memory()


@pytest.mark.parametrize("cache", [1, 2, True])
def test_custom_genetic_code_with_cache(cache):
    custom = GENETIC_CODES["1"] | {"TGA": "U"}
    seqs = ["ATGAAATTTGGGTGA", "ATG---NNNTGATG"]
    expected = ["MKFGU", "M-XUX"]

    assert pr.seqs.translate(seqs[0], genetic_code=custom, cache=cache) == expected[0]
    assert pr.seqs.translate(seqs, genetic_code=custom, cache=cache).tolist() == expected


@pytest.mark.parametrize("cache", [1, 2])
def test_codon_missing_from_custom_genetic_code_with_cache(cache):
    custom = {codon: aa for codon, aa in GENETIC_CODES["1"].items() if codon != "AAA"}

    assert pr.seqs.translate("ATGAAATTT", genetic_code=custom, cache=cache) == "MXF"
    assert pr.seqs.translate("ATGAAATTT", genetic_code=custom, unknown="?", cache=cache) == "M?F"
    with pytest.raises(ValueError, match="cannot find codon AAA"):
        pr.seqs.translate("ATGAAATTT", genetic_code=custom, unknown=None, cache=cache)


def test_custom_genetic_code_changed_between_cached_calls():
    custom = GENETIC_CODES["1"].copy()
    assert pr.seqs.translate("ATGTGA", genetic_code=custom, cache=1) == "M*"

    custom["TGA"] = "W"
    assert pr.seqs.translate("ATGTGA", genetic_code=custom, cache=1) == "MW"
