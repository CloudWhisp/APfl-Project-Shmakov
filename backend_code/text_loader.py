from typing import Dict, List
from os import listdir
from constants.constants import USER_TEXTS_PATH, USER_TEXTS_TEST_PATH
from pypdf import PdfReader


class TextLoader:
    """

    """

    def __init__(self) -> None:
        """

        """
        self.__user_data = USER_TEXTS_TEST_PATH

    def load(self) -> Dict[str, str | List[Dict[int, str]]]:
        """

        :return:
        """

        texts = {}
        if not listdir(self.__user_data):
            raise ValueError("Documents are not loaded into the system")
        for doc in sorted(self.__user_data.iterdir()):
            if str(doc).endswith('.pdf'):
                reader = PdfReader(doc)
                pages = []
                for page_number, page in enumerate(reader.pages, start=1):
                    text = page.extract_text()
                    if text is None:
                        raise ValueError("The PDF file is empty or unreadable")
                    pages.append({
                            "page": page_number,
                            "text": text.strip()
                        })
                    texts[str(doc.stem)] = pages
            elif str(doc).endswith('.txt'):
                with open(file=doc, mode='r', encoding="UTF-8") as text:
                    texts[str(doc.stem)] = str(text)
                    text.close()
            else:
                raise ValueError("Documents must be in either PDF or TXT format")

        return texts


textlod = TextLoader()
print(textlod.load())
