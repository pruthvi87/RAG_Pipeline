# RAG Pipeline

A small retrieval-augmented generation (RAG) API for asking questions about PDF documents. The application retrieves relevant text from a Chroma vector store, then sends that context to an OpenAI chat model to generate an answer.

> **Current implementation:** embeddings are generated with Amazon Bedrock (`amazon.titan-embed-text-v1`), and answers are generated with OpenAI `gpt-4o-mini`.

## How it works

1. PDFs are loaded from the `data/` directory.
2. Document text is split into chunks of 800 characters with 80 characters of overlap.
3. Chunks are embedded with Amazon Bedrock and stored in the local `chroma/` directory.
4. A question retrieves the five most similar chunks from Chroma.
5. The retrieved context and question are sent to `gpt-4o-mini` for an answer.

The API is implemented in `app.py`; the document loading, chunking, vector store, and query logic are in `document_loader.py`.

## Requirements

- Python 3.10 or later
- AWS credentials available through the AWS `default` profile, with access to Amazon Bedrock in `us-west-2` and the Titan Text Embeddings v1 model
- An OpenAI API key

Install the Python packages used by the application:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install fastapi uvicorn langchain langchain-community langchain-aws langchain-openai langchain-text-splitters chromadb pypdf
```

The repository does not currently include a dependency lockfile or `requirements.txt`; pin and record package versions for repeatable deployments.

## Configure credentials

Configure AWS credentials using the standard `default` profile, for example with `aws configure`. The code requests Bedrock embeddings in `us-west-2`.

Set the OpenAI key in the environment:

```bash
export OPENAI_API_KEY="your-api-key"
```

`document_loader.py` currently passes an empty string as `api_key` when creating `ChatOpenAI`. Update that initialization to read `OPENAI_API_KEY` (or provide a valid key there) before querying; the empty value in the checked-in code will prevent successful OpenAI requests.

## Prepare the vector store

Place PDF files in a directory named `data/` at the project root. The loader reads PDFs from this directory, but the checked-in code does not currently run the load, split, and indexing steps: the example calls are commented out. Index the PDFs before starting the API by invoking `RAGPipeline.load_documents()`, `RAGPipeline.split_documents(...)`, and `RAGPipeline.add_to_chroma(...)` from a setup script or Python session.

The Chroma database is stored in `chroma/`. Keep it available between runs so queries can use the indexed documents.

## Run the API

From the project root, start the development server:

```bash
python app.py
```

The server listens on `http://localhost:8000`. Interactive API documentation is available at `http://localhost:8000/docs`.

## API

### Health check

```http
GET /
```

Example response:

```json
{"status":"Server is running"}
```

### Ask a question

```http
POST /ask
Content-Type: application/json
```

Request body:

```json
{"question":"What equipment is needed to play the game?"}
```

Example with curl:

```bash
curl -X POST http://localhost:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"What equipment is needed to play the game?"}'
```

The response contains an `answer` field with the model output.

## Notes

- The repository includes `monopoly.pdf`, but the loader expects PDFs under `data/`; move or copy the PDF into that directory before indexing.
- The prompt asks the model to answer only from the retrieved context. Retrieval uses the five highest similarity matches.
- `document_loader.py` currently calls `RAGPipeline.query_rag(...)` at module import time. This can trigger a query whenever the module is imported, including when the API starts. Remove or guard that example call before using the module as a service.
- Review and clean up unused or duplicate LangChain imports as dependencies evolve.

