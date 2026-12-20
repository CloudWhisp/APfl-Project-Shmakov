import logging
import re

from sentence_transformers import SentenceTransformer
from src.proj.backend_code.chunk import Chunk

logger = logging.getLogger(__name__)


class TextProcessor:
    """Class for processing given texts"""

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
        Basic sentence split
        :param text: text to split
        :return:
        Sentence split text
        """
        return [
            sentence.strip()
            for sentence in re.split(r"(?<=[.!?])\s+", text)
            if sentence.strip()
        ]

    def count_tokens(self, text: str) -> int:
        """
        Counts token length of the input sentence
        :param text: text
        :return:
        Length of the text
        """
        return len(self.__tokenizer.encode(text, add_special_tokens=False))

    def _split_text_into_chunks(self, text: str, text_name: str) -> list[Chunk]:
        """
        Splits given text into chunks based on set chunk length
        :param text: text
        :param text_name: name of the document
        :return:
        List of Chunks
        """
        chunks = []
        chunk_id = len(self._chunks)
        current_sentences = []
        current_size = 0

        sentences = self.split_sentences(text)
        for sentence in sentences:
            sentence_size = self.count_tokens(sentence)

            if current_sentences and ((current_size + sentence_size) > self.chunk_size):
                chunks.append(
                    Chunk(
                        id=chunk_id,
                        text=" ".join(current_sentences),
                        text_name=text_name,
                        embedding=None,
                    )
                )
                chunk_id += 1
                current_sentences = [sentence]
                current_size = sentence_size
                continue

            current_sentences.append(sentence)
            current_size += sentence_size

        if current_sentences:
            chunks.append(
                Chunk(
                    id=chunk_id,
                    text=" ".join(current_sentences),
                    text_name=text_name,
                    embedding=None,
                )
            )

        return chunks

    def split_texts_into_chunks(self, texts: list[tuple[str, str]]) -> None:
        """
        Splits a list of texts into chunks and saves them
        :param texts: list of texts
        :return:
        """
        for text_name, text in texts:
            chunks = self._split_text_into_chunks(text=text, text_name=text_name)
            logger.info(f"Split {text_name} into chunks")
            self._chunks.extend(chunks)

    def get_chunks(self) -> list[Chunk]:
        """
        Chunk getter
        :return:
        """
        return self._chunks

    def encode_chunks(self) -> None:
        """
        Encodes chunks using model embeddings and saves the embeddings
        :return:
        """
        if not self._chunks:
            return

        texts = [f"passage: {chunk.text}" for chunk in self._chunks]

        embeddings = self.__model.encode(
            texts, batch_size=32, normalize_embeddings=True, convert_to_numpy=True
        )

        for chunk, embedding in zip(self._chunks, embeddings):
            chunk.embedding = embedding
