# FastAPI RAG Chatbot

Production-ready RAG (Retrieval-Augmented Generation) chatbot backend using Google Gemini and PostgreSQL with pgvector.

## Tech Stack

- **FastAPI** - Async web framework
- **PostgreSQL + pgvector** - Vector similarity search
- **SQLAlchemy** - Async ORM
- **Google Generative AI** - Gemini embeddings & generation (free tier)
- **python-dotenv** - Environment configuration

## Project Structure

```
app/
├── main.py              # Application entry, lifespan, middleware
├── core/
│   ├── config.py        # Settings from env
│   └── logging_config.py
├── database.py          # Async engine & session
├── models.py            # Document model (pgvector)
├── schemas.py           # Pydantic request/response
├── routes/
│   └── chat.py          # POST /chat
└── services/
    ├── embedding_service.py  # Gemini text-embedding-004
    ├── rag_service.py       # RAG pipeline
    └── gemini_service.py    # gemini-1.5-flash
```

## Quick Start

### 1. Get Google API Key

1. Go to [Google AI Studio](https://aistudio.google.com/apikey)
2. Create a free API key

### 2. Using Docker Compose (Recommended)

```bash
# Copy env and add your API key
cp .env.example .env
# Edit .env: set GOOGLE_API_KEY=your_key

# Start Postgres + API
docker-compose up -d

# API: http://localhost:8000
# Docs: http://localhost:8000/docs
```

### 3. Local Development

```bash
# Create virtual environment
python -m venv venv
venv\Scripts\activate   # Windows
# source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt

# Start Postgres (Docker)
docker-compose up -d postgres

# Copy env and set GOOGLE_API_KEY
cp .env.example .env

# Run API
uvicorn app.main:app --reload
```

## API

### POST /chat

**Request:**
```json
{
  "question": "What courses does Zaidi Tech offer?"
}
```

**Response:**
```json
{
  "answer": "Zaidi Tech offers FastAPI backend courses."
}
```

- Answers are generated **only** from the knowledge base (RAG)
- If no relevant context is found: `"I don't know"`

## Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `DATABASE_URL` | PostgreSQL connection string | `postgresql://postgres:postgres@localhost:5432/rag_chatbot` |
| `GOOGLE_API_KEY` | Gemini API key (required) | - |
| `GEMINI_MODEL` | Generation model | `gemini-1.5-flash` |
| `EMBEDDING_MODEL` | Embedding model | `models/text-embedding-004` |
| `RAG_TOP_K` | Documents to retrieve | `3` |
| `DEBUG` | Enable debug logging | `false` |

## Seed Data

On startup, if the `documents` table is empty, the app seeds:

- "Zaidi Tech offers FastAPI backend courses"
- "Support email is support@zaiditech.com"
- "We provide AI and blockchain services"
- "We are based in Pakistan"

## How RAG Works

1. **Embed** - User question → 768-dim vector (text-embedding-004)
2. **Retrieve** - Vector search: `ORDER BY embedding <-> query_vector LIMIT 3`
3. **Context** - Concatenate retrieved document contents
4. **Generate** - Send to Gemini with strict "answer from context only" prompt
5. **Fallback** - No relevant docs → "I don't know"

## License

MIT
