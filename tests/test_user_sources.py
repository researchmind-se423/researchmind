"""The user's own sources: links are normalised, non-PDFs are refused, ids are cited like papers."""
import pytest

import report
from state import Paper
from tools import pdf_parser, user_sources


def test_pdf_link_forms():
    assert user_sources.pdf_link("https://arxiv.org/abs/2005.10243") == "https://arxiv.org/pdf/2005.10243"
    assert user_sources.pdf_link("2005.10243v2") == "https://arxiv.org/pdf/2005.10243v2"
    assert user_sources.pdf_link("https://arxiv.org/pdf/2005.10243.pdf") == "https://arxiv.org/pdf/2005.10243"
    assert user_sources.pdf_link("10.1007/978-3-030-59710-8_6") == "https://doi.org/10.1007/978-3-030-59710-8_6"
    assert user_sources.pdf_link("https://example.org/a.pdf") == "https://example.org/a.pdf"
    with pytest.raises(ValueError):
        user_sources.pdf_link("not a link")


def test_upload_refuses_non_pdf_and_reads_a_pdf(tmp_path, monkeypatch):
    with pytest.raises(ValueError):
        user_sources.from_upload("x.pdf", b"<html>")
    import pymupdf
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "Abstract\nWe study contrastive learning for segmentation.")
    data = doc.tobytes()
    monkeypatch.setattr(pdf_parser, "_CACHE", tmp_path)
    paper = user_sources.from_upload("my_great-paper.pdf", data)
    assert paper.paper_id.startswith("user:") and paper.title == "my great paper"
    assert paper.source == user_sources.SOURCE and "contrastive" in paper.abstract
    assert pdf_parser._pdf_path(paper.paper_id).exists()


def test_user_ids_are_numbered_in_citations():
    papers = [Paper(paper_id="arxiv:1", title="A"), Paper(paper_id="user:ab12", title="Mine")]
    assert report.numbered_citations("X [user:ab12] [arxiv:1].", papers, links=False) == "X [2] [1]."
