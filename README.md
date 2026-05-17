# SHL Assessment Recommendation Agent

A conversational AI agent that recommends SHL Individual Test Solutions through dialogue. Built with **FastAPI** + **Groq LLM** + **FAISS** semantic search.

## Features

- **Clarify** vague queries before recommending
- **Recommend** 1–10 assessments with exact catalog names and URLs
- **Refine** shortlists when users change constraints
- **Compare** assessments based on catalog data
- **Refuse** off-topic queries, legal questions, non-SHL products
- **Anti-hallucination**: every recommendation is validated against the catalog

## Quick Start

### 1. Install Dependencies

```bash
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # macOS/Linux

pip install -r requirements.txt
```

### 2. Set Up Environment

```bash
cp .env.example .env
# Edit .env and add your Groq API key:
# GROQ_API_KEY=gsk_your_key_here
```

Get your free Groq API key at: https://console.groq.com/

### 3. Build the FAISS Index

```bash
python scripts/build_index.py
```

This embeds all ~300 assessments and saves the FAISS index to `data/faiss_index/`.

### 4. Run the Server

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Or:
```bash
python -m app.main
```

### 5. Test the API

**Health check:**
```bash
curl http://localhost:8000/health
# → {"status": "ok"}
```

**Chat:**
```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "user", "content": "I need a Java programming test for a mid-level developer"}
    ]
  }'
```

## API Endpoints

### `GET /health`
Returns `{"status": "ok"}` with HTTP 200.

### `POST /chat`

**Request:**
```json
{
  "messages": [
    {"role": "user", "content": "Hiring a Java developer who works with stakeholders"},
    {"role": "assistant", "content": "Sure. What is seniority level?"},
    {"role": "user", "content": "Mid-level, around 4 years"}
  ]
}
```

**Response:**
```json
{
  "reply": "Here are 5 assessments for a mid-level Java developer...",
  "recommendations": [
    {"name": "Java 8 (New)", "url": "https://www.shl.com/products/product-catalog/view/java-8-new/", "test_type": "K"},
    {"name": "OPQ32r", "url": "https://www.shl.com/products/product-catalog/view/opq32r/", "test_type": "P"}
  ],
  "end_of_conversation": false
}
```

## Project Structure

```
shl-recommender/
├── app/
│   ├── main.py          # FastAPI app, /health and /chat endpoints
│   ├── agent.py         # Core agent: RAG pipeline + LLM orchestration
│   ├── retriever.py     # FAISS semantic search
│   ├── catalog.py       # Catalog loader + validation indices
│   ├── prompts.py       # All prompt templates
│   └── schemas.py       # Pydantic request/response models
├── data/
│   ├── catalog.json     # SHL product catalog
│   └── faiss_index/     # Pre-built FAISS index
├── scripts/
│   ├── build_index.py   # Build FAISS index
│   └── scrape_catalog.py # Download catalog
├── tests/               # pytest test suite
├── eval/                # Evaluation harness + Recall@10
├── docs/approach.md     # 2-page approach document
├── Dockerfile
├── render.yaml          # Render deployment config
└── requirements.txt
```

## Running Tests

```bash
pytest tests/ -v
```

## Evaluation

```bash
# Start the server first, then:
python eval/run_eval.py --base-url http://localhost:8000
```

## Deployment

### Render (recommended)
1. Push to GitHub
2. Connect repo on [Render](https://render.com)
3. Set `GROQ_API_KEY` in environment variables
4. Deploy — the build step runs `build_index.py` automatically

### Docker
```bash
docker build -t shl-agent .
docker run -p 8000:8000 -e GROQ_API_KEY=gsk_... shl-agent
```

## Tech Stack

| Component | Technology | Rationale |
|-----------|-----------|-----------|
| API | FastAPI | Async, Pydantic validation, auto-docs |
| LLM | Groq (llama-3.3-70b-versatile) | Fast inference, free tier, JSON mode |
| Retrieval | FAISS + sentence-transformers | Lightweight, no external DB |
| Embeddings | all-MiniLM-L6-v2 | 384-dim, fast, good quality |
