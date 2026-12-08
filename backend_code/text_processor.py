import re
from typing import Dict, List, Tuple
from backend_code.chunk import Chunk
from sentence_transformers import SentenceTransformer


class TextProcessor:

    def __init__(
        self,
        model: SentenceTransformer,
        chunk_size: int = 250,
    ):
        self.__model = model
        self.__tokenizer = self.__model.tokenizer
        self._chunks = []
        self.chunk_size = chunk_size

    @staticmethod
    def split_sentences(text: str) -> list[str]:
        """

        :param text:
        :return:
        """
        return [
            sentence.strip()
            for sentence in re.split(r'(?<=[.!?])\s+', text)
            if sentence.strip()
        ]

    def count_tokens(self, text: str) -> int:
        """

        :param text:
        :return:
        """
        return len(
            self.__tokenizer.encode(
                text,
                add_special_tokens=False
            )
        )

    def _split_text_into_chunks(self, text: str, text_name: str) -> List[Chunk]:
        """

        :param text:
        :param text_name:
        :return:
        """
        chunks = []
        chunk_id = len(self._chunks)
        current_sentences = []
        current_size = 0

        sentences = self.split_sentences(text)
        for sentence in sentences:

            sentence_size = self.count_tokens(sentence)

            if current_sentences and ((current_size + sentence_size) >
                                      self.chunk_size):
                chunks.append(Chunk(
                    id=chunk_id,
                    text=" ".join(current_sentences),
                    text_name=text_name,
                    embedding=None
                    ))
                chunk_id += 1
                current_sentences = [sentence]
                current_size = sentence_size
                continue

            current_sentences.append(sentence)
            current_size += sentence_size

        if current_sentences:
            chunks.append(Chunk(
                id=chunk_id,
                text=" ".join(current_sentences),
                text_name=text_name,
                embedding=None
            ))

        return chunks

    def split_texts_into_chunks(self, texts: List[Tuple[str, str]]) -> None:
        """

        :param texts:
        :return:
        """
        for text_name, text in texts:
            chunks = self._split_text_into_chunks(text=text, text_name=text_name)
            self._chunks.extend(chunks)

    def get_chunks(self) -> List[Dict[str, str]]:
        """

        :return:
        """
        return self._chunks

    def encode_chunks(self) -> None:
        """

        :return:
        """
        if not self._chunks:
            return

        texts = [
            f"passage: {chunk.text}"
            for chunk in self._chunks
        ]

        embeddings = self.__model.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            convert_to_numpy=True
        )

        for chunk, embedding in zip(self._chunks, embeddings):
            chunk.embedding = embedding
