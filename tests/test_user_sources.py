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


def test_links_to_this_machine_or_the_local_network_are_refused(monkeypatch):
    def resolve(host, port):
        table = {"localhost": "127.0.0.1", "router.lan": "192.168.1.1", "meta.test": "169.254.169.254",
                 "example.org": "93.184.215.14"}
        return [(2, 1, 6, "", (table[host], port))]

    monkeypatch.setattr(user_sources.socket, "getaddrinfo", resolve)
    for url in ("http://localhost:8000/api/runs", "http://router.lan/a.pdf", "http://meta.test/latest",
                "file:///etc/passwd", "ftp://example.org/a.pdf"):
        assert not user_sources._public(url), url
        with pytest.raises(ValueError):
            user_sources._fetch(url)
    assert user_sources._public("https://example.org/a.pdf")


def test_a_redirect_to_the_local_network_is_refused(monkeypatch):
    monkeypatch.setattr(user_sources.socket, "getaddrinfo",
                        lambda host, port: [(2, 1, 6, "", ("127.0.0.1" if host == "localhost" else "93.184.215.14", port))])

    class Redirect:
        is_redirect = True
        headers = {"location": "http://localhost/secret"}
        def close(self): pass

    monkeypatch.setattr(user_sources.requests, "get", lambda *a, **k: Redirect())
    with pytest.raises(ValueError, match="public"):
        user_sources._fetch("https://example.org/a.pdf")
