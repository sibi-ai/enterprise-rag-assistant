"""
Orchestrator — FastAPI Server for RAG Pipeline
Paper: "Small Language Models + RAG + Tools: A Practical Blueprint for
        Enterprise-Ready AI Assistants Under a $100/Month Budget"
Author: Haseeb Ahmad | DOI: https://doi.org/10.5281/zenodo.17195112

Coordinates: retrieval → reranking → tool calls → SLM generation → citations
(Section 3 & 4.3 of the paper)
"""

import os
import time
import logging
from typing import List, Optional, Dict, Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import httpx

from rag_pipeline import RAGPipeline, RAGResponse

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Enterprise RAG Assistant",
    description="SLM + RAG + Tools API — Haseeb Ahmad (DOI: 10.5281/zenodo.17195112)",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Global pipeline instance
# ---------------------------------------------------------------------------

pipeline = RAGPipeline(
    dense_model=os.getenv("DENSE_MODEL", "BAAI/bge-m3"),
    reranker_model=os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
    top_k=int(os.getenv("TOP_K", "50")),
    top_m=int(os.getenv("TOP_M", "6")),
)

VLLM_URL = os.getenv("VLLM_URL", "http://localhost:8000/v1/chat/completions")
VLLM_MODEL = os.getenv("VLLM_MODEL", "meta-llama/Llama-3.1-8B-Instruct")

# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------

class IngestRequest(BaseModel):
    documents: List[Dict[str, str]]
    # Each dict: {"text": "...", "source": "...", "url": "...", "section": "..."}

class QueryRequest(BaseModel):
    question: str
    use_tools: bool = False
    max_tokens: int = 512
    temperature: float = 0.1

class Citation(BaseModel):
    source: str
    url: str
    section: str

class QueryResponse(BaseModel):
    answer: str
    citations: List[Citation]
    faithfulness_score: float
    latency_ms: float
    tool_calls: List[Dict] = []

class HealthResponse(BaseModel):
    status: str
    indexed_chunks: int
    vllm_url: str
    model: str

# ---------------------------------------------------------------------------
# Tool definitions (Section 3 — Tools component)
# ---------------------------------------------------------------------------

TOOLS = {
    "search_kb": {
        "description": "Search the knowledge base for additional context",
        "fn": lambda q: f"[KB Search results for: {q}]",  # replace with real KB call
    },
    "create_ticket": {
        "description": "Create a support ticket",
        "fn": lambda data: {"ticket_id": f"TKT-{int(time.time())}", "status": "created"},
    },
    "lookup_subscription": {
        "description": "Look up a customer subscription status",
        "fn": lambda customer_id: {"customer_id": customer_id, "plan": "Pro", "status": "active"},
    },
}

def execute_tool(tool_name: str, args: Dict[str, Any]) -> Any:
    if tool_name not in TOOLS:
        raise ValueError(f"Unknown tool: {tool_name}")
    return TOOLS[tool_name]["fn"](**args)

# ---------------------------------------------------------------------------
# Guardrails (Section 4.4)
# ---------------------------------------------------------------------------

BLOCKED_PATTERNS = [
    "ignore previous instructions",
    "jailbreak",
    "forget your system prompt",
    "act as dan",
]

def check_guardrails(text: str) -> bool:
    """Return True if text passes guardrails, False if blocked."""
    lowered = text.lower()
    for pattern in BLOCKED_PATTERNS:
        if pattern in lowered:
            logger.warning(f"Guardrail triggered: '{pattern}'")
            return False
    return True

# ---------------------------------------------------------------------------
# vLLM inference call
# ---------------------------------------------------------------------------

async def call_vllm(prompt: str, max_tokens: int = 512, temperature: float = 0.1) -> str:
    """Send prompt to vLLM server and return generated text."""
    payload = {
        "model": VLLM_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(VLLM_URL, json=payload)
            response.raise_for_status()
            data = response.json()
            return data["choices"][0]["message"]["content"]
    except Exception as e:
        logger.error(f"vLLM call failed: {e}")
        return f"[LLM unavailable: {str(e)}]"

# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok",
        indexed_chunks=len(pipeline.documents),
        vllm_url=VLLM_URL,
        model=VLLM_MODEL,
    )

@app.post("/ingest")
def ingest(request: IngestRequest):
    """Ingest documents into the RAG index."""
    pipeline.ingest(request.documents)
    return {
        "status": "indexed",
        "chunks": len(pipeline.documents),
        "documents": len(request.documents),
    }

@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """Run RAG pipeline for a user question."""
    t0 = time.time()

    # Guardrail check
    if not check_guardrails(request.question):
        raise HTTPException(status_code=400, detail="Query blocked by content policy.")

    # Retrieve + rerank
    rag: RAGResponse = pipeline.query(request.question, llm_fn=None)

    # Build prompt and call vLLM
    from rag_pipeline import SLMPrompter
    prompter = SLMPrompter()
    prompt = prompter.build_prompt(request.question, rag.passages)
    answer = await call_vllm(prompt, max_tokens=request.max_tokens, temperature=request.temperature)

    # Optional tool execution
    tool_calls = []
    if request.use_tools and "CALL TOOL" in answer:
        # Parse and execute tool calls from LLM output
        # Format expected: CALL TOOL: {"name": "tool_name", "args": {...}}
        import re, json as _json
        matches = re.findall(r'CALL TOOL:\s*(\{.*?\})', answer, re.DOTALL)
        for match in matches:
            try:
                call = _json.loads(match)
                result = execute_tool(call["name"], call.get("args", {}))
                tool_calls.append({"tool": call["name"], "result": result})
            except Exception as e:
                logger.warning(f"Tool call failed: {e}")

    latency_ms = (time.time() - t0) * 1000

    return QueryResponse(
        answer=answer,
        citations=[Citation(**c) for c in rag.citations],
        faithfulness_score=rag.faithfulness_score,
        latency_ms=round(latency_ms, 2),
        tool_calls=tool_calls,
    )

@app.post("/save-index")
def save_index(path: str = "index/"):
    pipeline.save_index(path)
    return {"status": "saved", "path": path}

@app.post("/load-index")
def load_index(path: str = "index/"):
    pipeline.load_index(path)
    return {"status": "loaded", "chunks": len(pipeline.documents)}

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("orchestrator:app", host="0.0.0.0", port=8080, reload=True)
