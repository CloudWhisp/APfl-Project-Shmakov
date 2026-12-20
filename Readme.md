# BERT-based Semantic Search system

## Description
Project made by Shmakov Ivan for semantic search based on BERT embeddings.
Upload your documents and fill in the query to start.

## Features
- PDF and TXT extensions upload
- Chunk splitting of the texts
- Text embeddings using pretrained SentenseTransformers 
- Cosine similarity semantic search
- API implementation using FastAPI.

## Technologies
- Python 3.11
- PyTorch
- Sentence Transformers
- NumPy

## Project structure
- src - source directory
  - proj
    - api - api related directory
    - backend_code - directory for implemented semantic search and document upload
    - constants - constants used in the project
- tests - pytests directory
  - fixtures - fixtures for pytests
-requirements.txt - requirements for the project

## Usage
To use the project you can:
1) launch the API and upload your documents via Swagger Ui 
2) Fill in the "query" field
3) (Optional) Determine how many top_k you want

The project works ONLY with TXT and PDF!

You can also adress the backend_code to use it for semantic search:

chunk.py - py.file containing Chunk class, responsible for storing information about the text parts
text_loader.py - py.file containing TextLoader which is responsible for retrieving uploaded via UI tests
text_processor.py - py.file containing TextProcessor class responsible for preprocessing text (splitting into chunks) and encoding chunks