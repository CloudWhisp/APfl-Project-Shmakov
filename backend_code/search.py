from typing import List, Tuple
from backend_code.chunk import Chunk
from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.metrics.pairwise import cosine_distances


class SearchEngine:
    """

    """

    def __init__(self,
                 chunks: List[Chunk],
                 model: SentenceTransformer):
        self.__chunks = chunks
        self.__model = model
        self.embeddings_matrix = None
        self.chunk_ids = None

    def build_matrix(self) -> None:
        self.embeddings_matrix = np.stack([
            chunk.embedding for chunk in self.__chunks
        ])

        self.chunk_ids = np.array([
            chunk.id for chunk in self.__chunks
        ])

    def search(self, query: str, top_k=2) -> List[Tuple[int, float]]:
        """

        :param query:
        :param top_k:
        :return:
        """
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
            (int(self.chunk_ids[i]), float(distances[i]))
            for i in best_indices
        ]
