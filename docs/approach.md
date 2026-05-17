# Approach Document: SHL Assessment Recommendation Agent

## 1. Design Overview

I built a conversational AI agent that recommends SHL Individual Test Solutions through dialogue. The agent handles four behaviors: **clarify** vague queries, **recommend** 1–10 assessments, **refine** shortlists on constraint changes, and **compare** assessments on request. It refuses off-topic queries and never hallucinates assessment data.

**Architecture:** Stateless FastAPI service → FAISS semantic retrieval → Groq LLM (llama-3.3-70b-versatile) → catalog-validated JSON response.

## 2. Retrieval Setup

**Embedding Model:** `all-MiniLM-L6-v2` (sentence-transformers) — 384-dim embeddings, fast inference, strong semantic quality for short texts.

**Index:** FAISS `IndexFlatIP` over normalized vectors (cosine similarity). Each assessment is embedded as a concatenation of: name, description, category keys, job levels, duration, and language info. This rich text captures both skill-domain semantics and metadata signals.

**Search Strategy:**
- Over-retrieve top 20 candidates per query to give the LLM sufficient options
- Multi-turn context: combine the last 2–3 user messages into a single retrieval query, so accumulated context (role + seniority + skills) improves retrieval precision
- Post-filter by metadata (job level, language, test type) when structured constraints are detected

**Why not a vector DB?** The catalog is ~300 entries — fits trivially in memory. FAISS adds no external dependency, starts instantly, and can be pre-built at deploy time.

## 3. Prompt Design

A single system prompt handles intent detection, response formatting, and behavioral control:

- **Behavioral rules** are explicit: when to clarify (missing job role/seniority), when to recommend, when to refuse
- **Anti-hallucination**: the prompt explicitly states "use ONLY the catalog data below" and "NEVER invent names or URLs"
- **Structured output**: Groq's `response_format={"type": "json_object"}` ensures valid JSON; the prompt defines the exact schema
- **Context injection**: retrieved assessments are formatted with name, URL, description, type codes, job levels, and duration — giving the LLM all grounding data it needs

I chose **not** to use a separate intent classifier. The LLM handles intent routing implicitly through the system prompt, which is simpler and avoids cascading errors from a misclassified intent.

## 4. Evaluation Approach

**Recall@10** measured against the 10 public conversation traces. Each trace is replayed turn-by-turn against the /chat endpoint; the final recommendations are compared to the labeled expected shortlist.

**Iteration process:**
1. Initial prompt → tested against traces → identified failure modes (over-clarifying, hallucinated URLs)
2. Added post-validation: every recommendation's name and URL are checked against the catalog lookup index; hallucinations are dropped or fuzzy-matched
3. Tuned retrieval: increased top_k from 10 to 20, which improved recall by giving the LLM more options to select from
4. Refined prompt: added explicit "do not recommend on Turn 1 for vague queries" rule to pass behavior probes

**Behavior probes tested:** off-topic refusal, vague query clarification, mid-conversation refinement, constraint honoring, no hallucinated URLs.

## 5. Stack Justification

| Component | Choice | Why |
|-----------|--------|-----|
| LLM | Groq llama-3.3-70b | Fast (<1s inference), free tier, strong JSON output |
| Retrieval | FAISS + MiniLM-L6 | Lightweight, no infra, pre-buildable |
| API | FastAPI | Native async, Pydantic validation, auto-docs |
| Deployment | Render/Docker | Free tier, simple, fast cold start |

**AI Tools Used:** Cursor/Gemini for code generation scaffolding, manually reviewed and debugged all components.
