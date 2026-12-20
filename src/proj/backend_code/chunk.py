from dataclasses import dataclass

from numpy import ndarray


@dataclass
class Chunk:
    """
    Class for storing split data of the texts
    """

    id: int
    text: str
    text_name: str
    embedding: ndarray | None
