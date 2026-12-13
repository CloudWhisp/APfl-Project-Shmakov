from typing import Dict
from pathlib import Path
from constants.constants import USER_TEXTS_PATH
from pypdf import PdfReader


class TextLoader:
    def __init__(self, path_to_docs: Path = USER_TEXTS_PATH):
        self.__user_data = path_to_docs

    def load(self) -> Dict[str, str]:
        """

        :return:
        """
        texts = {}

        docs = sorted(self.__user_data.iterdir())

        if not docs:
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
                    raise ValueError(
                        "The PDF file is empty or unreadable"
                    )

                texts[doc.stem] = text_parsed

            elif doc.suffix.lower() == ".txt":
                with open(doc, "r", encoding="utf-8") as file:
                    texts[doc.stem] = file.read()

            else:
                raise ValueError(
                    "Documents must be in either PDF or TXT format"
                )

        return texts
