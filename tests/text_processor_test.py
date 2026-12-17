"""

"""
import pytest
from sentence_transformers import SentenceTransformer

from backend_code.chunk import Chunk
from backend_code.text_processor import TextProcessor


@pytest.fixture(scope="session")
def model():
    return SentenceTransformer("intfloat/multilingual-e5-small")


@pytest.fixture
def text_processor(model):
    return TextProcessor(
        model=model,
        chunk_size=250
    )


def test_split_sentences():
    text = "Первое предложение. Второе предложение! Третье предложение?"

    result = TextProcessor.split_sentences(text)

    assert result == [
        "Первое предложение.",
        "Второе предложение!",
        "Третье предложение?"
    ]


def test_split_sentences_empty_text():
    result = TextProcessor.split_sentences("")

    assert result == []


def test_get_chunks(text_processor):
    chunks = text_processor.get_chunks()

    assert isinstance(chunks, list)
    assert all(isinstance(chunk, Chunk) for chunk in chunks)


def test_count_tokens(text_processor):
    text = "Это тестовая строка"

    result = text_processor.count_tokens(text)

    expected = len(
        text_processor._TextProcessor__tokenizer.encode(
            text,
            add_special_tokens=False
        )
    )

    assert result == expected


def test_split_text_into_chunks(text_processor):
    text_processor.chunk_size = 10

    text = (
        "Первое предложение. "
        "Второе предложение. "
        "Третье предложение."
    )

    chunks = text_processor._split_text_into_chunks(
        text=text,
        text_name="document"
    )

    assert len(chunks) > 0
    assert all(chunk.text for chunk in chunks)
    assert all(chunk.text_name == "document" for chunk in chunks)


def test_encode_chunks(text_processor):
    text_processor.split_texts_into_chunks([
        ("document", "Первое предложение. Второе предложение.")
    ])

    text_processor.encode_chunks()

    chunks = text_processor.get_chunks()

    assert len(chunks) > 0

    for chunk in chunks:
        assert chunk.embedding is not None
        assert chunk.embedding.shape == (384,)
