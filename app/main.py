"""
Web API for uploading documents and asking questions about them.
"""

import shutil
import tempfile
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from openai import OpenAIError
from pydantic import BaseModel

from app.answer import answer_question
from app.ingest import load_document
from app.providers import load_providers
from app.store import Store

load_dotenv()

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
STATIC_DIR = Path(__file__).resolve().parent / "static"

providers = load_providers()
stores = {}
for name, provider in providers.items():
    (DATA_DIR / name).mkdir(parents=True, exist_ok=True)
    stores[name] = Store(provider, DATA_DIR / name)
app = FastAPI(title="Document Chat")


class Question(BaseModel):
    """
    Request body of the ask endpoint.
    """

    question: str


def get_store(provider: str) -> Store:
    """
    Return the document index of a provider.

    Raises:
        HTTPException: If the provider is not available.
    """
    if provider not in stores:
        raise HTTPException(400, f"Provider is not available: {provider}")
    return stores[provider]


@app.exception_handler(OpenAIError)
def model_error(request: Request, error: OpenAIError):
    """
    Show model API failures as a readable message.
    """
    return JSONResponse({"detail": f"Model request failed: {error}"}, status_code=502)


@app.get("/")
def index():
    """
    Serve the web page.
    """
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/providers")
def list_providers():
    """
    Return the names of the available providers.
    """
    return list(providers)


@app.get("/api/documents")
def list_documents(provider: str = "local"):
    """
    Return the names of all uploaded documents.
    """
    return get_store(provider).documents()


@app.post("/api/documents")
def upload(files: list[UploadFile], provider: str = "local"):
    """
    Parse and index the uploaded files.

    Args:
        files: PDF or DOCX files.
        provider: Provider whose index receives the files.

    Returns:
        The names of the added files.

    Raises:
        HTTPException: If a file has an unsupported type or no text.
    """
    store = get_store(provider)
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
def delete(name: str, provider: str = "local"):
    """
    Remove a document from the index.
    """
    get_store(provider).remove(name)
    return {"removed": name}


@app.post("/api/ask")
def ask(body: Question, provider: str = "local"):
    """
    Answer a question from the uploaded documents.

    Raises:
        HTTPException: If the question is empty.
    """
    if not body.question.strip():
        raise HTTPException(400, "Question is empty")
    chunks = get_store(provider).search(body.question)
    return answer_question(providers[provider], body.question, chunks)
