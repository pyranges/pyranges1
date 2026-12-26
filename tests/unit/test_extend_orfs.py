"""extend_orfs gives the same result whatever chunk_size it reads the sequence in."""

from pathlib import Path

import pytest

import pyranges1 as pr

FILLER = "GCC"
STOP = "TAA"
START = "ATG"

# More codons than fit in one chunk of the default size, 900 nt.
FAR = 400


def extend(tmp_path: Path, upstream: str, downstream: str, strand: str, **kwargs) -> tuple[int, int]:
    """Extend a two-codon interval between these sequences, and return its extensions up and down."""
    pytest.importorskip("pyfaidx")
    seq = upstream + 2 * FILLER + downstream
    start, end = len(upstream), len(upstream) + 6
    if strand == "-":
        seq = pr.seqs.reverse_complement(seq)
        start, end = len(seq) - end, len(seq) - start
    fasta = tmp_path / "genome.fa"
    fasta.write_text(f">chr1\n{seq}\n")
    gr = pr.PyRanges({"Chromosome": ["chr1"], "Start": [start], "End": [end], "Strand": [strand]})

    result = pr.orfs.extend_orfs(gr, str(fasta), record_extensions=True, **kwargs)

    up, down = int(result["extension_up"].iloc[0]), int(result["extension_down"].iloc[0])
    assert int(result.lengths().iloc[0]) == 6 + up + down
    return up, down


@pytest.mark.parametrize("strand", ["+", "-"])
@pytest.mark.parametrize("chunk_size", [30, 900, 3000])
@pytest.mark.parametrize("keep_off_bounds", [True, False])
def test_stops_beyond_the_first_chunk(tmp_path: Path, strand: str, chunk_size: int, keep_off_bounds: bool) -> None:
    upstream = 5 * FILLER + STOP + START + FAR * FILLER
    downstream = FAR * FILLER + STOP + 5 * FILLER

    extensions = extend(tmp_path, upstream, downstream, strand, chunk_size=chunk_size, keep_off_bounds=keep_off_bounds)

    assert extensions == (3 * FAR + 3, 3 * FAR + 3)


@pytest.mark.parametrize("strand", ["+", "-"])
@pytest.mark.parametrize("chunk_size", [30, 900, 3000])
@pytest.mark.parametrize(("keep_off_bounds", "expected"), [(True, (1203, 1200)), (False, (1200, 0))])
def test_no_stop_before_the_end_of_the_sequence(
    tmp_path: Path, strand: str, chunk_size: int, keep_off_bounds: bool, expected: tuple[int, int]
) -> None:
    # The two and one extra bases do not make a codon.
    upstream = "CC" + FILLER + START + (FAR - 1) * FILLER
    downstream = FAR * FILLER + "G"

    extensions = extend(tmp_path, upstream, downstream, strand, chunk_size=chunk_size, keep_off_bounds=keep_off_bounds)

    assert extensions == expected


@pytest.mark.parametrize("strand", ["+", "-"])
@pytest.mark.parametrize("keep_off_bounds", [True, False])
@pytest.mark.parametrize("n_codons", [298, 299, 598])
def test_start_after_a_stop_at_the_edge_of_a_chunk(
    tmp_path: Path, strand: str, keep_off_bounds: bool, n_codons: int
) -> None:
    # With 298 and 598 codons, the stop is the 300th and 600th codon upstream: the last one read in a chunk of 900 nt.
    upstream = 5 * FILLER + STOP + START + n_codons * FILLER

    up, _ = extend(tmp_path, upstream, STOP, strand, keep_off_bounds=keep_off_bounds)

    assert up == 3 * n_codons + 3


def test_keep_off_bounds_with_starts_but_no_stops(tmp_path: Path) -> None:
    pytest.importorskip("pyfaidx")
    fasta = tmp_path / "genome.fa"
    with_start, without_start = FILLER + START + 3 * FILLER, 5 * FILLER
    fasta.write_text(f">chr1\n{with_start}\n>chr2\n{with_start}\n>chr3\n{without_start}\n")
    gr = pr.PyRanges({"Chromosome": ["chr1", "chr2", "chr3"], "Start": 9, "End": 12, "Strand": "+"})

    result = pr.orfs.extend_orfs(gr, str(fasta), keep_off_bounds=True)

    assert result["Start"].tolist() == [0, 0, 0]
    assert result["End"].tolist() == [15, 15, 15]
