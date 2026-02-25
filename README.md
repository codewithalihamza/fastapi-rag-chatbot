# FastAPI RAG Chatbot

RAG (Retrieval-Augmented Generation) chatbot backend using Google Gemini and PostgreSQL with pgvector.

## Tech Stack

- **FastAPI** - Async web framework
- **PostgreSQL + pgvector** - Vector similarity search
- **SQLAlchemy** - Async ORM
- **Google Generative AI** - Gemini embeddings & generation (free tier)
- **python-dotenv** - Environment configuration

## Prerequisites

1. **Python 3.11+**
2. **PostgreSQL** with **pgvector** extension
   - Install pgvector: https://github.com/pgvector/pgvector#installation
   - Or use a cloud PostgreSQL with pgvector (e.g. Supabase, Neon)
3. **Google API Key** from [Google AI Studio](https://aistudio.google.com/apikey)

## How to Run

### 1. Create virtual environment

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate      # Linux/Mac
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment

Create `.env` in the project root (or copy from `.env.example`):

```
GOOGLE_API_KEY=your_api_key_here
DATABASE_URL=postgresql://postgres:postgres@localhost:5432/rag_chatbot
```

- Create the database: `CREATE DATABASE rag_chatbot;`
- Ensure pgvector is enabled in your PostgreSQL instance

### 4. Run the app

```bash
uvicorn app.main:app --reload
```

- **API**: http://localhost:8000
- **Swagger docs**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

## Swagger Documentation

Open **http://localhost:8000/docs** for interactive API documentation. Use **Try it out** to test the `/chat` endpoint directly from the browser.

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

## Troubleshooting

### `password authentication failed for user "postgres"`

PostgreSQL is rejecting the credentials in `DATABASE_URL`. Fix it by:

1. **Set the correct password in `.env`**:
   ```
   DATABASE_URL=postgresql://postgres:YOUR_ACTUAL_PASSWORD@localhost:5432/rag_chatbot
   ```

2. **Ensure the database exists**:
   ```sql
   CREATE DATABASE rag_chatbot;
   ```

3. **Enable pgvector** (if not already):
   ```sql
   CREATE EXTENSION IF NOT EXISTS vector;
   ```

### `GOOGLE_API_KEY not configured`

Add your API key to `.env`:
```
GOOGLE_API_KEY=your_key_from_aistudio.google.com
```

## License

MIT
