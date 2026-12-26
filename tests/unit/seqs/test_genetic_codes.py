import pytest

import pyranges1 as pr


@pytest.mark.parametrize("genetic_code", [27, 28, 29, 30])
def test_ctg_is_leucine_in_nuclear_codes_27_to_30(genetic_code):
    """NCBI gc.prt 4.3 changed CTG from alanine to leucine in codes 27 to 30."""
    assert pr.seqs.translate("CTTCTCCTACTG", genetic_code=genetic_code) == "LLLL"
