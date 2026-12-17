import numpy as np
import pytest
from sentence_transformers import SentenceTransformer

from backend_code.text_processor import TextProcessor
from backend_code.chunk import Chunk
from backend_code.search import SearchEngine


@pytest.fixture(scope="session")
def model():
    """Load the embedding model once per test session."""
    return SentenceTransformer("intfloat/multilingual-e5-small")


@pytest.fixture
def chunks(model):
    """Create chunks with predefined embeddings."""
    texts = [
        "Мой бедный разум дошел не сразу до странной мысли: я - человек.",
        "Как-то раз в Карибском море захватили мы фрегат, он достался нам без боя; ликовал в ту ночь пират.",
        "Грохочет гром, сверкает молния в ночи, а на холме стоит безумец и кричит."
    ]
    return [
        Chunk(
            id=0,
            text=texts[0],
            text_name="медведь.txt",
            embedding=model.encode(
                texts[0],
                batch_size=32,
                normalize_embeddings=True,
                convert_to_numpy=True
            )

        ),
        Chunk(
            id=1,
            text=texts[1],
            text_name="хороший пират.txt",
            embedding=model.encode(
                texts[1],
                batch_size=32,
                normalize_embeddings=True,
                convert_to_numpy=True
            )
        ),
        Chunk(
            id=2,
            text=texts[2],
            text_name="дурак и молния.txt",
            embedding=model.encode(
                texts[2],
                batch_size=32,
                normalize_embeddings=True,
                convert_to_numpy=True
            )
        )
    ]


@pytest.fixture
def search_engine(chunks, model):
    """Create and initialize a search engine."""
    engine = SearchEngine(chunks=chunks, model=model)
    engine.build_matrix()
    return engine


def test_build_matrix(search_engine, chunks):
    """Check embeddings matrix construction."""
    assert search_engine.embeddings_matrix.shape == (3, 384)

    expected_matrix = np.stack([
        chunk.embedding for chunk in chunks
    ])

    np.testing.assert_array_equal(
        search_engine.embeddings_matrix,
        expected_matrix
    )


def test_search_returns_correct_number_of_results(search_engine):
    """Check the number of returned search results."""
    results = search_engine.search("пират", top_k=2)

    assert len(results) == 2


def test_search_returns_text_and_distance(search_engine):
    """Check the structure and types of search results."""
    results = search_engine.search("пират", top_k=2)

    for text, distance in results:
        assert isinstance(text, str)
        assert isinstance(distance, float)


def test_search_results_are_sorted(search_engine):
    """Check that results are sorted by ascending cosine distance."""
    results = search_engine.search("пират", top_k=3)

    distances = [distance for _, distance in results]

    assert distances == sorted(distances)


def test_search_returns_closest_chunk(search_engine):
    """Check that the closest chunk is returned first."""
    results = search_engine.search("пират", top_k=3)

    assert results[0][0] == (
        "Как-то раз в Карибском море захватили мы фрегат, он достался нам без боя; ликовал в ту ночь пират."
    )


@pytest.mark.parametrize("top_k", [0, -1, -10])
def test_search_invalid_top_k(search_engine, top_k):
    """Check that invalid top_k raises ValueError."""
    with pytest.raises(ValueError):
        search_engine.search("Король и Шут", top_k=top_k)


def test_search_top_k_larger_than_number_of_chunks(search_engine):
    """Check search when top_k exceeds the number of chunks."""
    with pytest.raises(ValueError):
        search_engine.search("Наутилус Помпилиус", top_k=10)
