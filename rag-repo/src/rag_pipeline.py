"""
RAG Pipeline — Hybrid BM25 + Dense Retrieval with Cross-Encoder Reranking
Paper: "Small Language Models + RAG + Tools: A Practical Blueprint for
        Enterprise-Ready AI Assistants Under a $100/Month Budget"
Author: Haseeb Ahmad (haseb_ahmad@yahoo.com)
DOI:    https://doi.org/10.5281/zenodo.17195112
"""

import os
import json
import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field

import torch
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi
import numpy as np
import faiss

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------

@dataclass
class Document:
    """A chunked document passage with metadata."""
    doc_id: str
    text: str
    source: str
    section: str = ""
    timestamp: str = ""
    url: str = ""
    chunk_index: int = 0

@dataclass
class RetrievedPassage:
    """A retrieved passage with its relevance score."""
    document: Document
    score: float
    retrieval_method: str  # "bm25", "dense", or "hybrid"


@dataclass
class RAGResponse:
    """Final response from the RAG pipeline."""
    answer: str
    passages: List[RetrievedPassage]
    citations: List[Dict[str, str]]
    faithfulness_score: float = 0.0
    tool_calls: List[Dict] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Document Chunker
# ---------------------------------------------------------------------------

class DocumentChunker:
    """
    Chunks documents into ~350-token passages with 50-token overlap.
    (Section 4.1 of the paper)
    """

    def __init__(self, chunk_size: int = 350, overlap: int = 50):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk_text(self, text: str, source: str, url: str = "", section: str = "") -> List[Document]:
        words = text.split()
        chunks = []
        step = self.chunk_size - self.overlap
        idx = 0

        while idx < len(words):
            chunk_words = words[idx: idx + self.chunk_size]
            chunk_text = " ".join(chunk_words)
            doc = Document(
                doc_id=f"{source}_chunk_{len(chunks)}",
                text=chunk_text,
                source=source,
                section=section,
                url=url,
                chunk_index=len(chunks),
            )
            chunks.append(doc)
            idx += step

        logger.info(f"Chunked '{source}' into {len(chunks)} passages.")
        return chunks


# ---------------------------------------------------------------------------
# Hybrid Retriever (BM25 + Dense FAISS)
# ---------------------------------------------------------------------------

class HybridRetriever:
    """
    Hybrid retriever combining BM25 sparse retrieval and dense FAISS retrieval.
    Implements union top-k=50 strategy from Section 4.1.
    """

    def __init__(self, dense_model_name: str = "BAAI/bge-m3", top_k: int = 50):
        self.top_k = top_k
        self.documents: List[Document] = []

        logger.info(f"Loading dense embedding model: {dense_model_name}")
        self.embedder = SentenceTransformer(dense_model_name)

        self.bm25: Optional[BM25Okapi] = None
        self.faiss_index: Optional[faiss.IndexFlatIP] = None
        self.dense_embeddings: Optional[np.ndarray] = None

    def index(self, documents: List[Document]):
        """Build BM25 and FAISS indexes from documents."""
        self.documents = documents
        tokenized = [doc.text.lower().split() for doc in documents]
        self.bm25 = BM25Okapi(tokenized)
        logger.info("BM25 index built.")

        logger.info("Computing dense embeddings (this may take a moment)...")
        texts = [doc.text for doc in documents]
        embeddings = self.embedder.encode(texts, batch_size=32, show_progress_bar=True, normalize_embeddings=True)
        self.dense_embeddings = embeddings.astype("float32")

        dim = embeddings.shape[1]
        self.faiss_index = faiss.IndexFlatIP(dim)
        self.faiss_index.add(self.dense_embeddings)
        logger.info(f"FAISS index built with {len(documents)} vectors (dim={dim}).")

    def retrieve(self, query: str) -> List[RetrievedPassage]:
        """Retrieve top-k candidates using hybrid BM25 + dense union."""
        if not self.documents:
            raise RuntimeError("Index is empty. Call .index(documents) first.")

        # BM25 retrieval
        bm25_scores = self.bm25.get_scores(query.lower().split())
        bm25_top_k = np.argsort(bm25_scores)[::-1][: self.top_k]
        bm25_set = {idx: bm25_scores[idx] for idx in bm25_top_k}

        # Dense retrieval
        query_vec = self.embedder.encode([query], normalize_embeddings=True).astype("float32")
        dense_scores, dense_indices = self.faiss_index.search(query_vec, self.top_k)
        dense_set = {int(idx): float(score) for idx, score in zip(dense_indices[0], dense_scores[0])}

        # Union and normalize scores
        all_indices = set(bm25_set.keys()) | set(dense_set.keys())
        max_bm25 = max(bm25_set.values()) if bm25_set else 1.0
        passages = []

        for idx in all_indices:
            bm25_norm = bm25_set.get(idx, 0.0) / (max_bm25 + 1e-9)
            dense_norm = dense_set.get(idx, 0.0)
            hybrid_score = 0.5 * bm25_norm + 0.5 * dense_norm

            passages.append(RetrievedPassage(
                document=self.documents[idx],
                score=hybrid_score,
                retrieval_method="hybrid",
            ))

        passages.sort(key=lambda p: p.score, reverse=True)
        return passages[: self.top_k]


# ---------------------------------------------------------------------------
# Cross-Encoder Reranker
# ---------------------------------------------------------------------------

class CrossEncoderReranker:
    """
    Cross-encoder reranker to refine top-k=50 → top-m=6.
    (Section 4.1 of the paper)
    """

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", top_m: int = 6):
        self.top_m = top_m
        logger.info(f"Loading cross-encoder: {model_name}")
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, passages: List[RetrievedPassage]) -> List[RetrievedPassage]:
        """Rerank passages using cross-encoder scores."""
        pairs = [(query, p.document.text) for p in passages]
        scores = self.model.predict(pairs)

        for passage, score in zip(passages, scores):
            passage.score = float(score)
            passage.retrieval_method = "reranked"

        passages.sort(key=lambda p: p.score, reverse=True)
        top = passages[: self.top_m]
        logger.info(f"Reranked {len(passages)} → top {len(top)} passages.")
        return top


# ---------------------------------------------------------------------------
# SLM Prompter
# ---------------------------------------------------------------------------

class SLMPrompter:
    """
    Builds structured prompts for SLMs with citation enforcement and self-check.
    (Section 4.2 of the paper)
    """

    SYSTEM_PROMPT = (
        "You are an enterprise AI assistant. "
        "Answer ONLY from the provided context passages. "
        "If the answer is not in the context, say: 'I don't know based on available documents' "
        "and suggest the closest relevant document. "
        "Always cite your sources using [Source: <title>] format."
    )

    def build_prompt(self, query: str, passages: List[RetrievedPassage]) -> str:
        context_blocks = []
        for i, p in enumerate(passages, 1):
            context_blocks.append(
                f"[{i}] Source: {p.document.source}\n"
                f"    URL: {p.document.url or 'N/A'}\n"
                f"    Content: {p.document.text}\n"
            )
        context = "\n".join(context_blocks)

        prompt = (
            f"{self.SYSTEM_PROMPT}\n\n"
            f"<context>\n{context}\n</context>\n\n"
            f"<question>{query}</question>\n\n"
            f"<instructions>\n"
            f"1. Answer using ONLY the context above.\n"
            f"2. Cite every claim with [Source: <name>].\n"
            f"3. If uncertain, say so and point to the closest document.\n"
            f"4. Self-check: Does your answer contradict any context passage? If yes, revise.\n"
            f"</instructions>\n\n"
            f"<final_answer>"
        )
        return prompt

    def extract_citations(self, passages: List[RetrievedPassage]) -> List[Dict[str, str]]:
        return [
            {"source": p.document.source, "url": p.document.url, "section": p.document.section}
            for p in passages
        ]


# ---------------------------------------------------------------------------
# Full RAG Pipeline
# ---------------------------------------------------------------------------

class RAGPipeline:
    """
    End-to-end RAG pipeline:
    Chunk → Index → Retrieve (hybrid) → Rerank → Prompt → Generate → Cite
    """

    def __init__(
        self,
        dense_model: str = "BAAI/bge-m3",
        reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        top_k: int = 50,
        top_m: int = 6,
        chunk_size: int = 350,
        overlap: int = 50,
    ):
        self.chunker = DocumentChunker(chunk_size=chunk_size, overlap=overlap)
        self.retriever = HybridRetriever(dense_model_name=dense_model, top_k=top_k)
        self.reranker = CrossEncoderReranker(model_name=reranker_model, top_m=top_m)
        self.prompter = SLMPrompter()
        self.documents: List[Document] = []

    def ingest(self, texts: List[Dict[str, str]]):
        """
        Ingest documents. Each dict: {"text": ..., "source": ..., "url": ..., "section": ...}
        """
        all_chunks = []
        for item in texts:
            chunks = self.chunker.chunk_text(
                text=item["text"],
                source=item.get("source", "unknown"),
                url=item.get("url", ""),
                section=item.get("section", ""),
            )
            all_chunks.extend(chunks)
        self.documents = all_chunks
        self.retriever.index(all_chunks)
        logger.info(f"Ingested {len(texts)} documents → {len(all_chunks)} total chunks.")

    def query(self, question: str, llm_fn=None) -> RAGResponse:
        """
        Run full RAG pipeline for a question.
        llm_fn: callable(prompt: str) -> str. If None, returns prompt only (for testing).
        """
        # Step 1: Hybrid retrieval
        candidates = self.retriever.retrieve(question)

        # Step 2: Rerank
        top_passages = self.reranker.rerank(question, candidates)

        # Step 3: Build prompt
        prompt = self.prompter.build_prompt(question, top_passages)
        citations = self.prompter.extract_citations(top_passages)

        # Step 4: Generate
        if llm_fn:
            answer = llm_fn(prompt)
        else:
            answer = "[LLM not connected — prompt ready for inference]"

        return RAGResponse(
            answer=answer,
            passages=top_passages,
            citations=citations,
        )

    def save_index(self, path: str):
        """Save FAISS index and document metadata to disk."""
        os.makedirs(path, exist_ok=True)
        faiss.write_index(self.retriever.faiss_index, os.path.join(path, "faiss.index"))
        meta = [
            {"doc_id": d.doc_id, "text": d.text, "source": d.source,
             "url": d.url, "section": d.section, "chunk_index": d.chunk_index}
            for d in self.documents
        ]
        with open(os.path.join(path, "metadata.json"), "w") as f:
            json.dump(meta, f, indent=2)
        logger.info(f"Index saved to {path}/")

    def load_index(self, path: str):
        """Load FAISS index and document metadata from disk."""
        self.retriever.faiss_index = faiss.read_index(os.path.join(path, "faiss.index"))
        with open(os.path.join(path, "metadata.json")) as f:
            meta = json.load(f)
        self.documents = [Document(**m) for m in meta]
        self.retriever.documents = self.documents
        # Rebuild BM25
        tokenized = [d.text.lower().split() for d in self.documents]
        self.retriever.bm25 = BM25Okapi(tokenized)
        logger.info(f"Index loaded from {path}/ ({len(self.documents)} chunks).")
