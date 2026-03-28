# LifeOS — Agentic RAG Memory Engine 🧠

> **Hackathon Project** — An emotionally intelligent, memory-augmented AI assistant powered by Google Gemini and a fully local Agentic RAG pipeline.

---

## What Is This?

LifeOS is an **Agentic Conversational AI** platform that remembers you across sessions. It combines:

- 🔍 **Retrieval-Augmented Generation (RAG)** — Finds relevant memories from past conversations before responding
- 🧠 **Long-Term Memory** — Automatically summarizes completed conversations and indexes them for future retrieval
- ⚡ **Google Gemini LLM** — Drives intelligent, context-aware responses
- 📦 **Local-First** — Vector storage runs on-device via Qdrant (no cloud DB required)
- 🌐 **OpenAI-Compatible API** — Drop-in replacement for `/v1/chat/completions`

---

## Architecture

```
User Message
     │
     ▼
ChatService ──► AgenticRAGEngine
                    │
                    ├─ Retriever (Qdrant, local)
                    │      └─ Fetches relevant memory chunks
                    │
                    ├─ Gemini LLM (context-augmented completion)
                    │      └─ Responds naturally; uses context only when relevant
                    │
                    └─ SessionStore → MemoryWorker (background)
                           └─ Summarizes completed conversations
                           └─ Ingests summaries back into Qdrant
```

---

## Prerequisites

| Requirement | Version |
|---|---|
| Python | 3.11 or 3.12 |
| pip | Latest |
| Google Gemini API Key | Free tier works |

---

## Setup (New Device)

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO.git
cd YOUR_REPO
```

### 2. Create a Virtual Environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> ⚠️ **Note on PyTorch:** If `torch` install is slow or fails, install it separately first:
> ```bash
> pip install torch --index-url https://download.pytorch.org/whl/cpu
> ```

### 4. Configure Your API Key

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_google_gemini_api_key_here
```

Get a free Gemini API key at: https://aistudio.google.com/app/apikey

### 5. Review Settings (Optional)

Open `settings.yaml` to customize:

```yaml
llm:
  mode: gemini          # LLM provider
  
embedding:
  mode: huggingface     # Local embeddings (no API key needed)

gemini:
  model: models/gemini-2.5-flash   # Change model here
```

### 6. Start the Server

```bash
python run_server.py
```

The server starts at: **http://localhost:8010**

Interactive API docs: **http://localhost:8010/docs**

---

## API Usage

### Chat (OpenAI-Compatible)

```bash
curl -X POST http://localhost:8010/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "Hello, who are you?"}],
    "conversation_id": "my-session-123"
  }'
```

### Ingest a Document

```bash
curl -X POST http://localhost:8010/v1/ingest/files \
  -F "files=@/path/to/your/document.pdf"
```

### List Ingested Documents

```bash
curl http://localhost:8010/v1/ingest/list
```

---

## Project Structure

```
├── app/
│   ├── components/         # Core components (LLM, Embedding, VectorStore)
│   │   ├── llm/            # Gemini LLM integration
│   │   ├── embedding/      # HuggingFace / Gemini embeddings
│   │   └── vector_store/   # Qdrant vector store wrapper
│   ├── server/
│   │   ├── chat/           # Chat service, agentic engine, session store
│   │   ├── ingest/         # Document ingestion pipeline
│   │   ├── agents/         # Background memory worker
│   │   └── tools/          # Agent tools (time, memory, session, document)
│   ├── settings/           # YAML-based configuration loader
│   ├── launcher.py         # FastAPI app factory
│   └── main.py             # Entry point
├── settings.yaml           # Main configuration
├── run_server.py           # Server startup script
├── requirements.txt        # Python dependencies
└── .env                    # API keys (NOT committed to git)
```

---

## Environment Variables

| Variable | Required | Description |
|---|---|---|
| `GEMINI_API_KEY` | ✅ Yes | Google Gemini API Key |
| `PORT` | ❌ No | Server port (default: `8010`) |
| `APP_ENV` | ❌ No | Environment name (default: `prod`) |

---

## Troubleshooting

### Server crashes on startup
- Make sure no other process is using port 8010: `netstat -ano | findstr :8010`
- Delete `local_data/` and restart — the DB will be rebuilt fresh

### "Qdrant already accessed by another instance"
- Only one instance of the server can run at a time with local Qdrant
- Kill all Python processes and restart

### Slow first startup
- The HuggingFace embedding model (`BAAI/bge-small-en-v1.5`) downloads on first run (~130MB)
- Subsequent startups are instant

### Chat returns "I encountered an error"
- Check your `GEMINI_API_KEY` is set correctly in `.env`
- Check server logs for the actual error message

---

## Built With

- [FastAPI](https://fastapi.tiangolo.com/) — Web framework
- [LlamaIndex](https://www.llamaindex.ai/) — RAG pipeline
- [Google Gemini](https://ai.google.dev/) — LLM
- [Qdrant](https://qdrant.tech/) — Vector database
- [Sentence Transformers](https://www.sbert.net/) — Local embeddings

---

## License

Apache 2.0 — see [LICENSE](LICENSE)
