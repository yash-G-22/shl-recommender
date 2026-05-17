

from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.agent import SHLAgent
from app.catalog import load_catalog
from app.retriever import CatalogRetriever
from app.schemas import ChatRequest, ChatResponse

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# Global agent instance — initialized during lifespan startup
_agent: SHLAgent | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan: load catalog + build FAISS index + init agent at startup."""
    global _agent

    groq_api_key = os.getenv("GROQ_API_KEY", "")
    if not groq_api_key:
        logger.error("GROQ_API_KEY not set. The /chat endpoint will not work.")
        # Don't crash — /health should still work for deployment health checks

    groq_model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

    try:
        logger.info("Loading SHL product catalog...")
        catalog = load_catalog()
        logger.info("Catalog loaded: %d assessments", len(catalog.assessments))

        logger.info("Initializing FAISS retriever...")
        retriever = CatalogRetriever(catalog)
        logger.info("Retriever ready")

        if groq_api_key:
            _agent = SHLAgent(
                catalog=catalog,
                retriever=retriever,
                groq_api_key=groq_api_key,
                model=groq_model,
            )
            logger.info("SHL Agent initialized with model: %s", groq_model)
        else:
            logger.warning("Agent not initialized — no GROQ_API_KEY")

    except Exception as e:
        logger.error("Failed to initialize: %s", e, exc_info=True)
        # Don't crash — allow /health to still respond

    yield

    # Cleanup (if needed)
    logger.info("Shutting down SHL Agent")


# Create the FastAPI app
app = FastAPI(
    title="SHL Assessment Recommendation Agent",
    description=(
        "A conversational AI agent that recommends SHL assessments "
        "based on job roles, skills, and hiring needs. "
        "Uses RAG (FAISS + sentence-transformers) and Groq LLM."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — allow all origins for testing/evaluation
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health_check():
    """Health check endpoint. Returns {"status": "ok"} with HTTP 200.

    The evaluator uses this to verify the service is alive.
    For cold-start hosting, the first /health call allows up to 2 minutes.
    """
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    
    if _agent is None:
        raise HTTPException(
            status_code=503,
            detail="Agent not initialized. Check GROQ_API_KEY environment variable.",
        )

    # Validate message count (evaluator caps at 8 turns)
    if len(request.messages) > 16:
        raise HTTPException(
            status_code=400,
            detail="Conversation exceeds maximum length (8 turns = 16 messages).",
        )

    start_time = time.time()

    try:
        # Convert Pydantic models to dicts for the agent
        messages = [
            {"role": msg.role, "content": msg.content}
            for msg in request.messages
        ]

        response = _agent.process_chat(messages)

        elapsed = time.time() - start_time
        logger.info(
            "Chat processed in %.2fs | recs=%d | eoc=%s",
            elapsed,
            len(response.recommendations),
            response.end_of_conversation,
        )

        return response

    except Exception as e:
        elapsed = time.time() - start_time
        logger.error("Chat error after %.2fs: %s", elapsed, e, exc_info=True)

        # Return a safe fallback rather than a 500 error
        return ChatResponse(
            reply="I apologize, but I had trouble processing your request. Could you please rephrase your question about SHL assessments?",
            recommendations=[],
            end_of_conversation=False,
        )


# Convenience: run directly with `python -m app.main`
if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("app.main:app", host="0.0.0.0", port=port, reload=True)
