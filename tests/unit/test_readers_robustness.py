import gzip
from pathlib import Path

import pytest

import pyranges1 as pr

BED6 = "chr1\t10\t20\tp1\t5\t+\nchr1\t30\t40\tp2\t6\t-\n"
BED14 = (
    "chr1\t10\t20\ta\t5\t+\t10\t20\t0\t1\t10,\t0,\tx\t1.5\n"
    "chr2\t30\t40\tb\t6\t-\t30\t40\t0\t1\t10,\t0,\ty\t2.5\n"
)


def _rows(gr: pr.PyRanges) -> list[tuple]:
    return list(zip(gr["Chromosome"].astype(str), gr["Start"], gr["End"], strict=True))


def test_read_bed_skips_track_and_browser_lines(tmp_path: Path) -> None:
    path = tmp_path / "peaks.bed"
    path.write_text('track name="peaks" description="x"\nbrowser position chr1:1-100\n# a comment\n' + BED6)
    gr = pr.read_bed(path)
    assert _rows(gr) == [("chr1", 10, 20), ("chr1", 30, 40)]
    assert gr["Strand"].tolist() == ["+", "-"]


def test_read_bed_reads_bgzip_by_content(tmp_path: Path) -> None:
    path = tmp_path / "peaks.bed.bgz"
    path.write_bytes(gzip.compress(BED6.encode()))
    assert _rows(pr.read_bed(path)) == [("chr1", 10, 20), ("chr1", 30, 40)]


def test_read_gff_reads_gff3_attributes(tmp_path: Path) -> None:
    gff3 = tmp_path / "a.gff"
    gff3.write_text("##gff-version 3\nchr1\tsrc\tgene\t11\t20\t.\t+\t.\tID=g1;Name=A\n")
    gr = pr.read_gff(gff3)
    assert gr["ID"].tolist() == ["g1"]
    assert gr["Name"].tolist() == ["A"]

    gtf = tmp_path / "a.gff2"
    gtf.write_text('chr1\tsrc\tgene\t11\t20\t.\t+\t.\tgene_id "g1"; gene_name "A";\n')
    assert pr.read_gff(gtf)["gene_id"].tolist() == ["g1"]


def test_read_gff_passes_gtf_options_on(tmp_path: Path) -> None:
    gtf = tmp_path / "a.gff2"
    gtf.write_text('chr1\tsrc\tgene\t11\t20\t.\t+\t.\tgene_id "g1"; tag "a"; tag "b";\n')
    assert pr.read_gff(gtf, duplicate_attr=True, ignore_bad=True)["tag"].tolist() == ["a,b"]


@pytest.mark.parametrize("header", [False, True])
@pytest.mark.parametrize("nrows", [None, 1])
@pytest.mark.parametrize("ncols", [13, 14])
def test_read_bed_with_more_than_12_columns(tmp_path: Path, ncols: int, nrows: int | None, header: bool) -> None:
    """The first columns became the index, so every other column got the wrong name."""
    path = tmp_path / "wide.bed"
    row = "\t".join(["chr1", "10", "20", *["x"] * (ncols - 3)]) + "\n"
    names = "\t".join(["chrom", "start", "end", *["extra"] * (ncols - 3)]) + "\n"
    path.write_text((names if header else "") + row * 2)

    with pytest.raises(ValueError, match=f"has {ncols} columns, but a BED file has at most 12"):
        pr.read_bed(path, nrows=nrows)


def test_read_bed_region_with_more_than_12_columns(tmp_path: Path) -> None:
    pysam = pytest.importorskip("pysam")
    path = tmp_path / "wide.bed"
    path.write_text("\t".join(["chr1", "10", "20", *["x"] * 11]) + "\n")
    indexed = pysam.tabix_index(str(path), preset="bed")

    with pytest.raises(ValueError, match="has 14 columns, but a BED file has at most 12"):
        pr.read_bed(indexed, region="chr1:1-100")


@pytest.mark.parametrize("use_pyarrow", [False, True])
@pytest.mark.parametrize("header", [False, True])
@pytest.mark.parametrize("nrows", [None, 2])
def test_read_bed_allow_extra_columns(tmp_path: Path, nrows: int | None, header: bool, use_pyarrow: bool) -> None:
    if use_pyarrow:
        pytest.importorskip("pyarrow")
    path = tmp_path / "wide.bed"
    names = "\t".join(["chrom", "start", "end", *(f"c{i}" for i in range(4, 15))]) + "\n"
    path.write_text((names if header else "") + BED14)

    before = pr.options.get_option("use_pyarrow")
    pr.options.set_option("use_pyarrow", use_pyarrow)
    try:
        gr = pr.read_bed(path, nrows=nrows, allow_extra_columns=True)
    finally:
        pr.options.set_option("use_pyarrow", before)

    assert _rows(gr) == [("chr1", 10, 20), ("chr2", 30, 40)]
    assert gr["Name"].tolist() == ["a", "b"]
    assert list(gr.columns[-3:]) == ["BlockStarts", "Column13", "Column14"]
    assert gr["Column13"].tolist() == ["x", "y"]
    assert gr["Column14"].tolist() == [1.5, 2.5]
    assert gr.to_bed() == BED14


def test_read_bed_region_allow_extra_columns(tmp_path: Path) -> None:
    pysam = pytest.importorskip("pysam")
    path = tmp_path / "wide.bed"
    path.write_text(BED14)
    indexed = pysam.tabix_index(str(path), preset="bed")

    gr = pr.read_bed(indexed, region="chr2", allow_extra_columns=True)

    assert _rows(gr) == [("chr2", 30, 40)]
    assert gr["Column14"].tolist() == [2.5]


def test_read_bed_with_12_columns(tmp_path: Path) -> None:
    path = tmp_path / "bed12.bed"
    path.write_text("chr1\t10\t20\tn\t5\t+\t10\t20\t0\t1\t10,\t0,\n")

    gr = pr.read_bed(path)

    assert _rows(gr) == [("chr1", 10, 20)]
    assert gr.shape == (1, 12)
