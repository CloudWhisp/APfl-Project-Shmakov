"""
Tests for text retrieving
"""

from pathlib import Path

import pytest

from backend_code.text_loader import TextLoader


class FakePage:
    """
    Replacement for a real pdf file
    """
    def __init__(self, text):
        self.text = text

    def extract_text(self):
        return self.text


class FakePdfReader:
    """
    Raplacement for a pypdf PdfReader
    """
    def __init__(self, path):
        self.pages = [
            FakePage("Текст первой страницы."),
            FakePage("Текст второй страницы.")
        ]
        self.__path = path


def test_load_multipage_pdf(tmp_path, monkeypatch):
    """2 page pdf loading test"""
    pdf_path = tmp_path / "sample.pdf"
    pdf_path.touch()

    monkeypatch.setattr(
        "backend_code.text_loader.PdfReader",
        FakePdfReader
    )

    loader = TextLoader(tmp_path)

    result = loader.load()

    assert result == [(
        "sample", "Текст первой страницы.\nТекст второй страницы."
    )]


def test_load_empty_pdf(tmp_path, monkeypatch):
    """Empty pdf loading test"""
    pdf_path = tmp_path / "empty.pdf"
    pdf_path.touch()

    class EmptyPdfReader:
        def __init__(self, path):
            self.pages = [FakePage(None)]
            self.__path = path

    monkeypatch.setattr(
        "backend_code.text_loader.PdfReader",
        EmptyPdfReader
    )

    loader = TextLoader(tmp_path)

    with pytest.raises(ValueError, match="empty or unreadable"):
        loader.load()


def test_load_empty_directory(tmp_path):
    """Test empty user texts directory"""
    loader = TextLoader(tmp_path)

    with pytest.raises(ValueError, match="Documents are not loaded"):
        loader.load()


def test_load_unsupported_format(tmp_path):
    """Loaded anything other than TXT or PDF"""
    file_path = tmp_path / "document.docx"
    file_path.touch()

    loader = TextLoader(tmp_path)

    with pytest.raises(ValueError, match="PDF or TXT"):
        loader.load()


def test_load_txt(tmp_path):
    """TXT extension load test"""
    file_path = tmp_path / "sample.txt"
    file_path.write_text(
        "Тестовый текст",
        encoding="utf-8"
    )

    loader = TextLoader(tmp_path)

    result = loader.load()

    assert result == [("sample", "Тестовый текст")]


FIXTURES = Path(__file__).parent / "fixtures"


def test_real_pdf_extraction(tmp_path):
    """PDF extension load test"""
    import shutil

    shutil.copy(FIXTURES / "sample.pdf", tmp_path / "sample.pdf")

    loader = TextLoader(tmp_path)
    result = loader.load()
    assert isinstance(result, list) and result[0][1] != ''
