from dataclasses import dataclass

from numpy import ndarray


@dataclass
class Chunk:
    id: int
    text: str
    text_name: str
    embedding: ndarray | None
