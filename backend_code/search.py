
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_distances

from backend_code.chunk import Chunk


class SearchEngine:
    """

    """

    def __init__(self,
                 chunks: list[Chunk],
                 model: SentenceTransformer):
        self.__chunks = chunks
        self.__model = model
        self.embeddings_matrix = None
        self._chunk_ids = None

    def build_matrix(self) -> None:
        self.embeddings_matrix = np.stack([
            chunk.embedding for chunk in self.__chunks
        ])

        self._chunk_ids = np.array([
            chunk.id for chunk in self.__chunks
        ])

    def search(self, query: str, top_k=2) -> list[tuple[str, float]]:
        """

        :param query:
        :param top_k:
        :return:
        """
        if top_k <= 0:
            raise ValueError("Top-k must have a positive value!")
        if top_k > len(self.__chunks):
            raise ValueError("The text is too small to have so many chunks")

        query_embedding = self.__model.encode(
            query,
            batch_size=32,
            normalize_embeddings=True,
            convert_to_numpy=True
        )

        distances = cosine_distances(
            query_embedding.reshape(1, -1),
            self.embeddings_matrix
        )[0]

        best_indices = np.argsort(distances)[:top_k]

        return [
            (self.__chunks[int(self._chunk_ids[i])].text,
             float(distances[i]))
            for i in best_indices
        ]
