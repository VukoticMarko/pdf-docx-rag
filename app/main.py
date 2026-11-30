"""
Web API for uploading documents and asking questions about them.
"""

import shutil
import tempfile
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from openai import OpenAI
from pydantic import BaseModel

from app.answer import answer_question
from app.ingest import load_document
from app.store import Store

load_dotenv()

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)
STATIC_DIR = Path(__file__).resolve().parent / "static"

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
store = Store(client, DATA_DIR)
app = FastAPI(title="Document Chat")


class Question(BaseModel):
    """
    Request body of the ask endpoint.
    """

    question: str


@app.get("/")
def index():
    """
    Serve the web page.
    """
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/documents")
def list_documents():
    """
    Return the names of all uploaded documents.
    """
    return store.documents()


@app.post("/api/documents")
def upload(files: list[UploadFile]):
    """
    Parse and index the uploaded files.

    Args:
        files: PDF or DOCX files.

    Returns:
        The names of the added files.

    Raises:
        HTTPException: If a file has an unsupported type or no text.
    """
    added = []
    for file in files:
        suffix = Path(file.filename).suffix.lower()
        if suffix not in (".pdf", ".docx"):
            raise HTTPException(400, f"{file.filename}: only PDF and DOCX are supported")
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            shutil.copyfileobj(file.file, tmp)
        try:
            chunks = load_document(Path(tmp.name), file.filename)
        finally:
            Path(tmp.name).unlink()
        if not chunks:
            raise HTTPException(400, f"{file.filename}: no extractable text (scanned PDF?)")
        store.add(chunks)
        added.append(file.filename)
    return {"added": added}


@app.delete("/api/documents/{name}")
def delete(name: str):
    """
    Remove a document from the index.
    """
    store.remove(name)
    return {"removed": name}


@app.post("/api/ask")
def ask(body: Question):
    """
    Answer a question from the uploaded documents.

    Raises:
        HTTPException: If the question is empty.
    """
    if not body.question.strip():
        raise HTTPException(400, "Question is empty")
    return answer_question(client, body.question, store.search(body.question))
