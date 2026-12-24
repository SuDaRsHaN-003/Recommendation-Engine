# Recommendation Engine

Recommendation Engine is a collection of proof-of-concept Retrieval-Augmented
Generation (RAG) applications. The projects use local, OpenAI-compatible LLM
endpoints and retrieval over product, restaurant-menu, or PDF content to produce
recommendations.

The three applications are kept as separate variants in one repository. They
share the general RAG pattern, but each has its own data source, retrieval
setup, and API.

## Projects

| Project | Purpose | Flask entry point | Main request endpoint |
| --- | --- | --- | --- |
| [E-COM](E-COM/) | Recommend products from a product catalog and Chroma vector store. | [product_recommendation_api.py](E-COM/product_recommendation_api.py) | `POST /recommend` |
| [POC-RES-DB](POC-RES-DB/) | Recommend restaurant dishes from persisted vegan and general-menu Chroma stores. | [restaurant_recommendation_api.py](POC-RES-DB/restaurant_recommendation_api.py) | `POST /query` |
| [POC-RES-PDF](POC-RES-PDF/) | Retrieve restaurant-menu content from a PDF and generate recommendations; includes feedback handling. | [restaurant_pdf_recommendation_api.py](POC-RES-PDF/restaurant_pdf_recommendation_api.py) | `POST /query` |

Other exploratory material is in [initial tests](<initial tests/>) and
[RES-QD](RES-QD/).

## How the POCs work

In general, each application retrieves relevant source content, passes it with
the user's query to an LLM, and returns a recommendation. The implementations
use LangChain components, Hugging Face sentence-transformer embeddings, and
Chroma. Some variants also use BM25 retrieval and CrossEncoder reranking.

The RAG answer strategies include `stuff`, `map_reduce`, and `refine`, where
available. The restaurant database POC also checks whether a query is in its
food domain; the PDF POC contains successive pipeline experiments with
different domain guards.

## Python packages

The combined dependency inventory is in
[packages-used.txt](packages-used.txt). It covers third-party imports and
runtime backends used across all three POCs; Python standard-library and
transitive dependencies are omitted. The list is unpinned, so it is an
inventory rather than a reproducible lock file.

From the repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r packages-used.txt
```

You also need a local OpenAI-compatible LLM server. The applications currently
use `http://localhost:1234/v1`; make sure the configured model is available on
that server. The database-backed POCs require PostgreSQL and their expected
tables. Existing Chroma indexes or the source data and database needed to
build them are also required.

## Running an API

Run commands from the repository root. The first two applications use paths
relative to the current working directory for their Chroma stores.

```powershell
# Product recommendations
python .\E-COM\product_recommendation_api.py

# Restaurant recommendations using database-backed Chroma stores
python .\POC-RES-DB\restaurant_recommendation_api.py

# Restaurant recommendations using PDF retrieval
python .\POC-RES-PDF\restaurant_pdf_recommendation_api.py
```

Each API listens on port `5000` by default, so run only one at a time unless
you change the port. The PDF API currently binds to `0.0.0.0` and enables
Flask debug mode; use it only in a trusted development environment.

### Example requests

The E-COM endpoint accepts `query` and an optional `mode` (`stuff`,
`map_reduce`, or `refine`):

```powershell
Invoke-RestMethod -Uri http://localhost:5000/recommend `
  -Method Post -ContentType "application/json" `
  -Body '{"query":"Suggest a curved monitor for gaming","mode":"map_reduce"}'
```

The restaurant database and PDF APIs accept a query at `/query`. The PDF API
also accepts optional `mode` and `top_k` fields.

Health checks are available at `/check` for E-COM and the PDF API.

## Data and configuration notes

- The database-backed scripts expect a local PostgreSQL database and tables to
  already be configured. Database connection settings are currently embedded
  in source files; replace them with environment-based configuration before
  publishing. Do not commit real passwords or API credentials.
- [pdf_document_retriever.py](POC-RES-PDF/pdf_document_retriever.py) currently
  points to a machine-specific PDF path. Update it to the location of your
  menu PDF before starting the PDF API.
- [load_restaurant_csv_data.py](POC-RES-DB/load_restaurant_csv_data.py) uses
  machine-specific CSV paths. Update those paths before running the loader.
- Chroma stores and datasets are present under the POC directories. Decide
  whether they are appropriate to publish; large required files may need Git
  LFS, while reproducible generated data may be better excluded and rebuilt.
- Add a `.gitignore` before committing so Python caches, virtual environments,
  local `.env` files, and other generated files are not uploaded.

## Current status

These are research and demonstration POCs, not a single production-ready
service. Their APIs, data requirements, and pipeline variants differ. The
numbered pipeline experiments have descriptive filenames, but their public
class names may still include version suffixes.
