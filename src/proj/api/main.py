import logging
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from sentence_transformers import SentenceTransformer
from src.proj.backend_code.search import SearchEngine
from src.proj.backend_code.text_loader import TextLoader
from src.proj.backend_code.text_processor import TextProcessor
from src.proj.constants.constants import USER_TEXTS_PATH
from src.proj.constants.logging_config import setup_logging

setup_logging()
logger = logging.getLogger(__name__)

app = FastAPI()

ALLOWED_EXTENSIONS = {".pdf", ".txt"}

USER_TEXTS_PATH.mkdir(parents=True, exist_ok=True)

model = SentenceTransformer("intfloat/multilingual-e5-small")


@app.get("/")
async def root():
    return {"message": "api is running"}


@app.get("/ping")
async def ping():
    return {"status": "ok"}


@app.post("/upload")
async def upload_documents(
    files: list[UploadFile] = File(...),  # noqa: B008
):
    logger.info("Document upload is in process")
    uploaded_files = []

    for file in files:
        if not file.filename:
            logger.exception("Upload failed")
            raise HTTPException(status_code=400, detail="File must have a name")

        extension = Path(file.filename).suffix.lower()

        if extension not in ALLOWED_EXTENSIONS:
            logger.exception("Upload failed")
            raise HTTPException(
                status_code=400, detail=f"Unsupported file format: {extension}"
            )

        content = await file.read()

        if not content:
            logger.exception("Upload failed")
            raise HTTPException(
                status_code=400, detail=f"File {file.filename} is empty"
            )

        file_path = USER_TEXTS_PATH / Path(file.filename).name
        file_path.write_bytes(content)

        uploaded_files.append(file.filename)
    logger.info("Document upload is complete")
    return {"uploaded": len(uploaded_files), "files": uploaded_files}


@app.get("/documents")
async def get_documents():
    documents = [file.name for file in USER_TEXTS_PATH.iterdir() if file.is_file()]

    return {"documents": documents}


@app.post("/search")
async def search_documents(query: str, top_k: int = 3):
    logger.info("Document search started")
    if top_k <= 0:
        logger.exception("Document search failed")
        raise HTTPException(status_code=400, detail="top_k must be positive")

    if not top_k:
        logger.exception("Document search failed")
        raise HTTPException(status_code=400, detail="top_k must be positive")

    if not query:
        logger.exception("Document search failed")
        raise HTTPException(status_code=400, detail="Search query cannot be empty")

    if not USER_TEXTS_PATH.exists() or not any(
        file.is_file() for file in USER_TEXTS_PATH.iterdir()
    ):
        logger.exception("Document search failed")
        raise HTTPException(
            status_code=400, detail="Documents are not loaded into the system"
        )

    logger.info("Loading documents into program")
    text_loader = TextLoader(USER_TEXTS_PATH)
    texts = text_loader.load()

    text_processor = TextProcessor(model=model, chunk_size=250)
    logger.info("Splitting texts into chunks")
    text_processor.split_texts_into_chunks(texts)
    logger.info("Encoding chunks")
    text_processor.encode_chunks()

    logger.info("Starting text search")
    search_engine = SearchEngine(model=model, chunks=text_processor.get_chunks())
    logger.info("Building matrix")
    search_engine.build_matrix()
    results = search_engine.search(query, top_k=top_k)

    if not results:
        logger.exception("Document search failed")
        raise HTTPException(status_code=404, detail="No relevant documents found")

    logger.info("Document search is complete")
    return {"query": query, "top_k": top_k, "results": results}
