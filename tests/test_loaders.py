"""Tests for all document loaders."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.ingestion.loaders.base import RawDocument
from src.ingestion.loaders.loader_factory import LoaderFactory
from src.ingestion.loaders.markdown_loader import MarkdownLoader
from src.ingestion.loaders.text_loader import TextLoader
from src.ingestion.loaders.html_loader import HTMLLoader


# ── Factory ────────────────────────────────────────────────────────────────────

class TestLoaderFactory:
    def test_dispatches_markdown(self, sample_md):
        loader = LoaderFactory.get(sample_md)
        assert isinstance(loader, MarkdownLoader)

    def test_dispatches_text(self, sample_txt):
        loader = LoaderFactory.get(sample_txt)
        assert isinstance(loader, TextLoader)

    def test_dispatches_html(self, sample_html):
        loader = LoaderFactory.get(sample_html)
        assert isinstance(loader, HTMLLoader)

    def test_raises_on_unknown_extension(self, tmp_path):
        unknown = tmp_path / "file.xyz"
        unknown.write_text("content")
        from src.ingestion.loaders.base import UnsupportedFormatError
        with pytest.raises(UnsupportedFormatError, match=".xyz"):
            LoaderFactory.get(unknown)

    def test_supported_extensions_list(self):
        exts = LoaderFactory.supported_extensions()
        assert ".md" in exts
        assert ".pdf" in exts
        assert ".html" in exts
        assert ".txt" in exts


# ── Markdown loader ────────────────────────────────────────────────────────────

class TestMarkdownLoader:
    def test_returns_list_of_raw_documents(self, sample_md):
        docs = MarkdownLoader().load(sample_md)
        assert isinstance(docs, list)
        assert len(docs) >= 1
        assert all(isinstance(d, RawDocument) for d in docs)

    def test_content_not_empty(self, sample_md):
        docs = MarkdownLoader().load(sample_md)
        for doc in docs:
            assert doc.content.strip(), "Document content should not be blank"

    def test_section_headings_extracted(self, sample_md):
        docs = MarkdownLoader().load(sample_md)
        headings = [d.metadata.section_heading for d in docs if d.metadata.section_heading]
        # The fixture has multiple headings
        assert len(headings) >= 2, f"Expected ≥2 headings, got {headings}"

    def test_metadata_source_file_set(self, sample_md):
        docs = MarkdownLoader().load(sample_md)
        for doc in docs:
            assert doc.metadata.source_file
            assert doc.metadata.file_type == "markdown"

    def test_raw_text_preserved(self, sample_md):
        docs = MarkdownLoader().load(sample_md)
        raw = sample_md.read_text(encoding="utf-8")
        # raw_text should be the original file content
        for doc in docs:
            assert doc.raw_text == raw

    def test_metadata_serialisation(self, sample_md):
        doc = MarkdownLoader().load(sample_md)[0]
        d = doc.metadata.to_dict()
        # All values must be JSON-primitive (str/int/float/bool)
        for key, val in d.items():
            assert isinstance(val, (str, int, float, bool)), \
                f"Metadata key '{key}' has non-primitive value: {type(val)}"


# ── Text loader ────────────────────────────────────────────────────────────────

class TestTextLoader:
    def test_returns_documents(self, sample_txt):
        docs = TextLoader().load(sample_txt)
        assert len(docs) >= 1

    def test_detects_rst_headings(self, sample_txt):
        docs = TextLoader().load(sample_txt)
        headings = [d.metadata.section_heading for d in docs if d.metadata.section_heading]
        assert len(headings) >= 1, "Should detect at least one RST heading"

    def test_detects_all_caps_headings(self, tmp_path):
        doc_file = tmp_path / "caps.txt"
        doc_file.write_text(
            "DATA INGESTION:\nThis section covers ingestion.\n\nDATA PROCESSING:\nThis section covers processing.",
            encoding="utf-8",
        )
        docs = TextLoader().load(doc_file)
        headings = [d.metadata.section_heading for d in docs if d.metadata.section_heading]
        assert len(headings) >= 1

    def test_fallback_to_single_doc(self, tmp_path):
        no_headings = tmp_path / "flat.txt"
        no_headings.write_text("Just a flat paragraph of text with no detectable headings.", encoding="utf-8")
        docs = TextLoader().load(no_headings)
        assert len(docs) >= 1


# ── HTML loader ────────────────────────────────────────────────────────────────

class TestHTMLLoader:
    def test_returns_documents(self, sample_html):
        docs = HTMLLoader().load(sample_html)
        assert len(docs) >= 1

    def test_strips_script_tags(self, sample_html):
        docs = HTMLLoader().load(sample_html)
        all_text = " ".join(d.content for d in docs)
        # The fixture has console.log in a <script> tag
        assert "console.log" not in all_text, "Script content should be stripped"

    def test_strips_nav_footer(self, sample_html):
        docs = HTMLLoader().load(sample_html)
        all_text = " ".join(d.content for d in docs)
        assert "All rights reserved" not in all_text, "Footer content should be stripped"

    def test_section_headings_from_h_tags(self, sample_html):
        docs = HTMLLoader().load(sample_html)
        headings = [d.metadata.section_heading for d in docs if d.metadata.section_heading]
        assert len(headings) >= 2, f"Expected ≥2 headings from HTML, got {headings}"

    def test_preserves_meaningful_content(self, sample_html):
        docs = HTMLLoader().load(sample_html)
        all_text = " ".join(d.content for d in docs).lower()
        # The fixture contains these phrases in the main content
        assert "authorization" in all_text or "bearer" in all_text

    def test_file_type_metadata(self, sample_html):
        docs = HTMLLoader().load(sample_html)
        for doc in docs:
            assert doc.metadata.file_type == "html"


# ── PDF loader ────────────────────────────────────────────────────────────────

class TestPDFLoader:
    def test_returns_one_doc_per_page(self, sample_pdf):
        from src.ingestion.loaders.pdf_loader import PDFLoader
        docs = PDFLoader().load(sample_pdf)
        assert len(docs) >= 1

    def test_page_numbers_set(self, sample_pdf):
        from src.ingestion.loaders.pdf_loader import PDFLoader
        docs = PDFLoader().load(sample_pdf)
        for doc in docs:
            assert doc.metadata.page_number is not None
            assert doc.metadata.page_number >= 1

    def test_file_type_pdf(self, sample_pdf):
        from src.ingestion.loaders.pdf_loader import PDFLoader
        docs = PDFLoader().load(sample_pdf)
        for doc in docs:
            assert doc.metadata.file_type == "pdf"
