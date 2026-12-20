import logging

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_distances
from src.proj.backend_code.chunk import Chunk

logger = logging.getLogger(__name__)


class SearchEngine:
    """
    Class for obtaining the most relevant chunks of information
    """

    def __init__(self, chunks: list[Chunk], model: SentenceTransformer):
        self.__chunks = chunks
        self.__model = model
        self.embeddings_matrix = None
        self._chunk_ids = None

    def build_matrix(self) -> None:
        """
        Building and saving matrix of chunk encodings for a
        cosine similarity search
        :return:
        """
        self.embeddings_matrix = np.stack([chunk.embedding for chunk in self.__chunks])

        self._chunk_ids = np.array([chunk.id for chunk in self.__chunks])

    def search(self, query: str, top_k=2) -> list[tuple[str, float]]:
        """
        Function for cosine similarity search
        :param query: query for search
        :param top_k: number of top relevant chunks
        :return:
        list of top_k most relevant chunks and their cosine similarity distance
        """
        if top_k <= 0:
            logger.exception("Search failed")
            raise ValueError("Top-k must have a positive value!")
        if top_k > len(self.__chunks):
            logger.exception("Search failed")
            raise ValueError("The text is too small to have so many chunks")

        query_embedding = self.__model.encode(
            query, batch_size=32, normalize_embeddings=True, convert_to_numpy=True
        )

        distances = cosine_distances(
            query_embedding.reshape(1, -1), self.embeddings_matrix
        )[0]

        best_indices = np.argsort(distances)[:top_k]

        return [
            (self.__chunks[int(self._chunk_ids[i])].text, float(distances[i]))
            for i in best_indices
        ]
