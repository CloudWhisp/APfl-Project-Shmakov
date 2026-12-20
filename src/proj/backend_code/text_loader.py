import logging
from pathlib import Path

from pypdf import PdfReader
from src.proj.constants.constants import USER_TEXTS_PATH

logger = logging.getLogger(__name__)


class TextLoader:
    """Class for retrieving texts that were loaded by the user"""

    def __init__(self, path_to_docs: Path = USER_TEXTS_PATH):
        self.__user_data = path_to_docs

    def load(self) -> list[tuple[str, str]]:
        """
        Retrieving the texts from the path where they were previously saved via api
        :return:
        List consisting of (document name, document text)
        """
        texts = []

        docs = sorted(self.__user_data.iterdir())

        if not docs:
            logger.exception("Document load failed")
            raise ValueError("Documents are not loaded into the system")

        for doc in docs:
            if not doc.is_file():
                continue

            if doc.suffix.lower() == ".pdf":
                reader = PdfReader(doc)
                pages_text = []

                for page in reader.pages:
                    page_text = page.extract_text() or ""
                    pages_text.append(page_text)

                text_parsed = "\n".join(pages_text)

                if not text_parsed.strip():
                    logger.exception("Document load failed")
                    raise ValueError("The PDF file is empty or unreadable")

            elif doc.suffix.lower() == ".txt":
                with open(doc, "r", encoding="utf-8") as file:
                    text_parsed = file.read()

            else:
                logger.exception("Document load failed")
                raise ValueError("Documents must be in either PDF or TXT format")

            texts.append((doc.stem, text_parsed))

        return texts
