# Mini-RAG

A full-stack Retrieval-Augmented Generation (RAG) application for asking natural-language questions about PDF documents. Mini-RAG extracts and indexes document content locally, retrieves the most relevant passages for each question, and uses Google Gemini to generate grounded answers with page-level source citations.

## Project Overview

Mini-RAG demonstrates a practical end-to-end RAG workflow with a focused, developer-friendly architecture. Users upload PDF documents through a React interface, and the FastAPI backend extracts the text, divides it into overlapping chunks, generates vector embeddings, and stores them in a persistent local FAISS index.

When a user submits a question, the backend embeds the query, performs cosine-similarity search against the indexed content, and supplies the most relevant passages to Google Gemini. The generated response is returned with references to the source file and page numbers used during retrieval.

The project is designed for local development and serves as a compact reference implementation for document ingestion, semantic search, and grounded question answering.

## Tech Stack

### Backend

- **Python** — Backend application language
- **FastAPI** — REST API framework and request validation
- **LangChain** — Google Gemini chat and embedding integrations
- **Google Gemini API** — Embedding generation and answer generation
- **FAISS** — Local vector similarity search and persistent indexing
- **PyPDF2** — PDF text extraction
- **NumPy** — Embedding matrix preparation and normalization
- **python-dotenv** — Local environment variable management

### Frontend

- **React** — Component-based user interface
- **Vite** — Frontend development server and production bundler
- **JavaScript** — Client-side application logic
- **CSS** — Responsive dark-mode interface
- **Fetch API** — Communication with the FastAPI backend

## Features

- Upload and ingest text-based PDF documents
- Validate PDF type, size, and extractable content
- Extract text while retaining file and page metadata
- Split document text into overlapping chunks for retrieval
- Generate document and query embeddings with Google Gemini
- Store embeddings in a persistent local FAISS vector index
- Retrieve relevant passages using cosine similarity
- Ask questions through a conversational chat interface
- Generate context-grounded answers with Google Gemini
- Display source filenames and page citations with each answer
- Preserve the local vector store across backend restarts
- Provide responsive upload, loading, success, and error states

## Project Structure

```text
mini-rag/
├── main.py                  # FastAPI application and RAG pipeline
├── README.md
├── .env                     # Local secrets; create this file manually
├── data/                    # Generated FAISS index and chunk metadata
│   ├── index.faiss
│   └── chunks.json
└── frontend/
    ├── package.json
    ├── index.html
    └── src/
        ├── App.jsx          # Upload and chat interface
        ├── App.css          # Application styling
        ├── index.css
        └── main.jsx
```

The `data/` directory is created automatically after the first successful PDF upload.

## How to Run Locally

### Prerequisites

Install the following before starting:

- Python 3.10 or later
- Node.js 20.19 or later
- npm
- A Google Gemini API key

### 1. Clone and enter the project

```bash
git clone <repository-url>
cd mini-rag
```

Replace `<repository-url>` with the URL of your repository. If the project is already available locally, open a terminal in its root directory.

### 2. Configure and start the backend

Create a Python virtual environment:

```bash
python -m venv .venv
```

Activate the environment on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

Install the backend dependencies:

```bash
python -m pip install fastapi uvicorn python-multipart pypdf2 langchain langchain-google-genai faiss-cpu numpy python-dotenv
```

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_google_api_key
```

Optional model and storage settings can also be specified:

```env
GEMINI_CHAT_MODEL=gemini-3.5-flash
GEMINI_EMBEDDING_MODEL=gemini-embedding-2
RAG_DATA_DIR=data
```

Start the FastAPI development server:

```bash
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

The backend is now available at `http://127.0.0.1:8000`. Interactive API documentation is available at `http://127.0.0.1:8000/docs`.

### 3. Configure and start the frontend

Open a second terminal, enter the frontend directory, and install its dependencies:

```bash
cd frontend
npm install
```

Start the Vite development server:

```bash
npm run dev
```

Open the local URL displayed by Vite, normally `http://127.0.0.1:5173` or `http://localhost:5173`.

### 4. Use the application

1. Select a text-based PDF using the file picker.
2. Choose **Upload PDF** and wait for indexing to complete.
3. Enter a question about the uploaded document in the chat field.
4. Choose **Send** to receive a grounded answer with source page citations.

Scanned or image-only PDFs are not processed because this project does not include optical character recognition. Convert those documents with an OCR tool before uploading them.

## API Endpoints

### `POST /upload`

Accepts a PDF as `multipart/form-data`, extracts its text, generates embeddings, and adds the resulting chunks to the local FAISS index.

- Form field: `file`
- Maximum file size: 20 MB
- Supported format: PDF with extractable text

### `POST /chat`

Accepts a JSON question, retrieves relevant PDF chunks, and returns a grounded answer with source metadata.

Example request:

```json
{
  "message": "What are the main conclusions in this document?"
}
```

Example response:

```json
{
  "answer": "The document concludes that...",
  "sources": [
    {
      "file": "example.pdf",
      "page": 4,
      "score": 0.8123
    }
  ]
}
```

## Local Data and Indexing

The FAISS index and chunk metadata are saved under `data/` by default. Additional uploads are appended to the existing index.

An index can only be searched with the embedding model and dimensionality used to create it. If the embedding configuration changes, remove the existing `data/` directory and upload the documents again to rebuild the index.

## Production Build

To create an optimized frontend build:

```bash
cd frontend
npm run build
```

The generated static assets are written to `frontend/dist/`.
