# Simple Document Search App

This is a simple app that lets you chat with an LLM about your own PDF and DOCX files.

You upload files, ask a question and get an answer that comes **only** from those files. With every answer you also see where it came from: the document, the page or paragraphs, and the exact quote.

It can run fully offline on your machine with **Ollama**, or with **OpenAI** models if you add an API key. You switch between them right in the web page. App provides requirements.txt for dependency instalation.

---

## Features

- Upload **PDF** and **DOCX** files through the browser
- **Hybrid search**: semantic embeddings + BM25 keyword search, merged with Reciprocal Rank Fusion
- **Grounded answers**: the model may use only the retrieved excerpts
- **Verified citations**: every quote is checked against the source text (fuzzy match) and unverifiable quotes are dropped
- Says *"I could not find the answer in the uploaded documents."* instead of guessing
- Two providers, each with its own index:
  - **Local (Ollama)**: `qwen3:14b` for answers, `bge-m3` for embeddings (multilingual)
  - **OpenAI**: `gpt-4.1-mini` for answers, `text-embedding-3-small` for embeddings

---

## How it works

```
UPLOAD
file -> ingest.py (extract text, clean, split into chunks) -> store.py (embed, keyword index, save to data/<provider>/)

QUESTION
question -> store.search (top 8 chunks, hybrid) -> answer.py (LLM answer + quote check) -> answer + citations
```

#### When you upload a file

1. **The app reads your file.** This happens in `ingest.py`. A PDF is read one page at a time, so the app knows which page each piece of text came from. A Word file has no fixed pages, so the app groups every 8 paragraphs together and remembers their numbers instead.
2. **It tidies the text and cuts it into pieces.** Extra spaces are removed and words broken across two lines are joined again. The text is then divided into small pieces (called chunks) of up to 180 words. When a page or paragraph group is longer than that, neighbouring pieces repeat 40 words, so an idea isn't lost where the cut happens.
3. **It saves everything for later.** `store.py` turns each piece into a list of numbers that captures its meaning (an embedding) and also indexes its words for keyword search. It all stays on disk in `data/local/` or `data/openai/`, so your documents are still there after a restart.

#### When you ask a question

1. **The app looks for the most relevant pieces.** `store.search` checks both which pieces mean something similar to your question and which ones share words with it. It combines the two results and picks the best 8.
2. **The model writes an answer.** `answer.py` gives the model only those pieces. The model has to answer from them and copy the exact sentences it relied on.
3. **The app checks the quotes.** Each quote is compared with the original text, allowing for tiny differences. Quotes that don't match are thrown out. If none are left, the app tells you it could not find the answer instead of guessing.

### Project structure

| Path | Purpose |
|---|---|
| `app/main.py` | FastAPI app and REST API |
| `app/providers.py` | Ollama / OpenAI configuration (models, clients, embedding size) |
| `app/ingest.py` | Parses PDF/DOCX and splits text into chunks |
| `app/store.py` | Embeddings, BM25 index, hybrid search, persistence |
| `app/answer.py` | Prompts the model and verifies citations |
| `app/static/index.html` | Web interface |
| `run.bat` Windows helper script 
| `requirements.txt` | Python dependencies (FastAPI, Uvicorn, PyMuPDF, python-docx, OpenAI SDK, NumPy, rank-bm25, RapidFuzz, ...) |
| `data/` | Saved indexes (created automatically) |

---

## Requirements

- **Windows** (the helper scripts are `.bat` files)
- **Python 3.10+**; all Python packages are listed in `requirements.txt` and installed automatically by `run.bat`
- For the local version: **[Ollama](https://ollama.com/download)** and enough RAM/VRAM for `qwen3:14b` (~9 GB download; roughly 16 GB RAM or a GPU with 10+ GB VRAM recommended)
- For the OpenAI version: an **OpenAI API key**

---

## Option 1: Run locally with Ollama (free, offline)

1. **Install Ollama** from <https://ollama.com/download> and make sure it is running (it listens on `http://localhost:11434`).

2. **Download the models**:

   ```powershell
   ollama pull qwen3:14b
   ollama pull bge-m3
   ```

   > Low on memory? Use a smaller chat model, e.g. `ollama pull qwen3:8b`, and change `"qwen3:14b"` in `app/providers.py`.

3. **Start the app**:

   ```powershell
   .\run.bat
   ```

   `run.bat` does the boring part for you: it creates a `.venv`, installs `requirements.txt` and starts the server.

4. Open **<http://localhost:8000>**, keep **Local (Ollama)** selected, upload documents and ask questions.

---

## Option 2: Run with OpenAI (ChatGPT models)

1. Copy the example config and add your key:

   ```powershell
   copy .env.example .env
   ```

   ```env
   OPENAI_API_KEY=sk-...
   ```

2. **Start the app**:

   ```powershell
   .\run.bat
   ```

3. Open **<http://localhost:8000>** and choose **OpenAI** in the provider dropdown.

> No API key? Then OpenAI stays greyed out as *"OpenAI (no API key)"*. And if you only use OpenAI, you don't need Ollama running.

**Using both:** if you have a key and Ollama is running, switch whenever you like. Just keep in mind that each one has its **own** documents (their embeddings don't mix), so you need to upload your files to both.

---
## Turning off the app

```
Stop the server with `Ctrl+C`
```

---

## API

`GET /api/providers` tells you which providers are available. To see  documents, call `GET /api/documents`. You upload new ones with `POST /api/documents` (multipart, field `files`) and remove one with `DELETE /api/documents/{name}`. To ask something, send `{"question": "..."}` to `POST /api/ask`.

---

## Limitations

- Scanned PDFs (images without a text layer) are rejected; there is no OCR.
- From DOCX files only body paragraphs are read: tables, headers, footers and footnotes are skipped.
- PDF page numbers are the position in the file, which can differ from the number printed on the page.
- Uploading a file with the same name replaces the previous version.

## Some Ollama errors I've found

Ollama has to be running while you use the local version, so keep its terminal window open.

**Connection error** means Ollama isn't running. Start it with:

```powershell
ollama serve
```

If it says the port is already in use, it's running already.

**model 'bge-m3' not found** means Ollama is running but can't see your models. If you haven't downloaded them yet:

```powershell
ollama pull bge-m3
ollama pull qwen3:14b
```

If you keep your models in a different folder, tell Ollama where they are before starting it (same PowerShell window):

```powershell
$env:OLLAMA_MODELS="C:\path\to\models"
ollama serve
```
