"""
Evaluation Harness — Faithfulness, Context Relevancy, Answer Relevancy
Paper: "Small Language Models + RAG + Tools: A Practical Blueprint for
        Enterprise-Ready AI Assistants Under a $100/Month Budget"
Author: Haseeb Ahmad | DOI: https://doi.org/10.5281/zenodo.17195112

Implements offline evaluation metrics from Section 5.1 of the paper:
  - Faithfulness       (answer grounded in retrieved context)
  - Context Relevancy  (retrieved passages match the question)
  - Answer Relevancy   (answer addresses the question)
  - Recall@k           (retrieval coverage)
"""

import json
import logging
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Callable

import numpy as np
from sentence_transformers import SentenceTransformer, util

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Evaluation Data Structures
# ---------------------------------------------------------------------------

@dataclass
class EvalSample:
    """One labeled QA sample for offline evaluation."""
    question: str
    ground_truth_answer: str
    relevant_doc_ids: List[str] = field(default_factory=list)  # for Recall@k

@dataclass
class EvalResult:
    """Evaluation result for one sample."""
    question: str
    generated_answer: str
    faithfulness: float
    context_relevancy: float
    answer_relevancy: float
    recall_at_k: float

@dataclass
class EvalReport:
    """Aggregate report across all samples."""
    num_samples: int
    avg_faithfulness: float
    avg_context_relevancy: float
    avg_answer_relevancy: float
    avg_recall_at_k: float
    results: List[EvalResult] = field(default_factory=list)

    def print_summary(self):
        print("\n" + "=" * 55)
        print("  RAG Evaluation Report")
        print("=" * 55)
        print(f"  Samples evaluated   : {self.num_samples}")
        print(f"  Faithfulness        : {self.avg_faithfulness:.4f}")
        print(f"  Context Relevancy   : {self.avg_context_relevancy:.4f}")
        print(f"  Answer Relevancy    : {self.avg_answer_relevancy:.4f}")
        print(f"  Recall@k            : {self.avg_recall_at_k:.4f}")
        print("=" * 55)

    def to_dict(self) -> Dict:
        return {
            "num_samples": self.num_samples,
            "avg_faithfulness": round(self.avg_faithfulness, 4),
            "avg_context_relevancy": round(self.avg_context_relevancy, 4),
            "avg_answer_relevancy": round(self.avg_answer_relevancy, 4),
            "avg_recall_at_k": round(self.avg_recall_at_k, 4),
        }


# ---------------------------------------------------------------------------
# Metric Implementations
# ---------------------------------------------------------------------------

class SemanticSimilarityScorer:
    """
    Scores semantic similarity between text pairs using sentence embeddings.
    Used as proxy for faithfulness and relevancy metrics.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        logger.info(f"Loading similarity model: {model_name}")
        self.model = SentenceTransformer(model_name)

    def score(self, text_a: str, text_b: str) -> float:
        """Cosine similarity between two texts. Range: [0, 1]."""
        emb_a = self.model.encode(text_a, convert_to_tensor=True)
        emb_b = self.model.encode(text_b, convert_to_tensor=True)
        return float(util.cos_sim(emb_a, emb_b).item())

    def score_batch(self, pairs: List[tuple]) -> List[float]:
        """Score multiple (text_a, text_b) pairs efficiently."""
        texts_a = [p[0] for p in pairs]
        texts_b = [p[1] for p in pairs]
        embs_a = self.model.encode(texts_a, convert_to_tensor=True, batch_size=32)
        embs_b = self.model.encode(texts_b, convert_to_tensor=True, batch_size=32)
        scores = util.cos_sim(embs_a, embs_b).diagonal().tolist()
        return scores


def compute_faithfulness(
    answer: str,
    context_passages: List[str],
    scorer: SemanticSimilarityScorer,
) -> float:
    """
    Faithfulness: Is the answer grounded in the retrieved context?
    Computed as max cosine similarity between answer and any context passage.
    Higher = more grounded. (Section 5.1)
    """
    if not context_passages:
        return 0.0
    scores = [scorer.score(answer, passage) for passage in context_passages]
    return float(np.max(scores))


def compute_context_relevancy(
    question: str,
    context_passages: List[str],
    scorer: SemanticSimilarityScorer,
) -> float:
    """
    Context Relevancy: Do retrieved passages match the question?
    Computed as mean cosine similarity between question and each passage.
    Higher = more relevant retrieval. (Section 5.1)
    """
    if not context_passages:
        return 0.0
    scores = [scorer.score(question, passage) for passage in context_passages]
    return float(np.mean(scores))


def compute_answer_relevancy(
    question: str,
    answer: str,
    scorer: SemanticSimilarityScorer,
) -> float:
    """
    Answer Relevancy: Does the answer address the question?
    Computed as cosine similarity between question and answer.
    Higher = more on-topic. (Section 5.1)
    """
    return scorer.score(question, answer)


def compute_recall_at_k(
    retrieved_doc_ids: List[str],
    relevant_doc_ids: List[str],
) -> float:
    """
    Recall@k: Fraction of relevant documents retrieved in top-k.
    (Section 5.1)
    """
    if not relevant_doc_ids:
        return 1.0
    retrieved_set = set(retrieved_doc_ids)
    relevant_set = set(relevant_doc_ids)
    hits = len(retrieved_set & relevant_set)
    return hits / len(relevant_set)


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------

class RAGEvaluator:
    """
    Offline evaluation harness for the RAG pipeline.
    Runs all metrics across a labeled test set and produces a report.
    """

    def __init__(self, similarity_model: str = "all-MiniLM-L6-v2"):
        self.scorer = SemanticSimilarityScorer(similarity_model)

    def evaluate_sample(
        self,
        sample: EvalSample,
        generated_answer: str,
        retrieved_passages: List[str],
        retrieved_doc_ids: List[str],
    ) -> EvalResult:
        faithfulness = compute_faithfulness(generated_answer, retrieved_passages, self.scorer)
        context_rel = compute_context_relevancy(sample.question, retrieved_passages, self.scorer)
        answer_rel = compute_answer_relevancy(sample.question, generated_answer, self.scorer)
        recall = compute_recall_at_k(retrieved_doc_ids, sample.relevant_doc_ids)

        return EvalResult(
            question=sample.question,
            generated_answer=generated_answer,
            faithfulness=faithfulness,
            context_relevancy=context_rel,
            answer_relevancy=answer_rel,
            recall_at_k=recall,
        )

    def evaluate_dataset(
        self,
        samples: List[EvalSample],
        rag_fn: Callable,  # fn(question) -> (answer, passages, doc_ids)
    ) -> EvalReport:
        """
        Evaluate the full dataset.
        rag_fn: callable(question: str) -> (answer: str, passages: List[str], doc_ids: List[str])
        """
        results = []
        for i, sample in enumerate(samples):
            logger.info(f"Evaluating sample {i+1}/{len(samples)}: {sample.question[:60]}...")
            answer, passages, doc_ids = rag_fn(sample.question)
            result = self.evaluate_sample(sample, answer, passages, doc_ids)
            results.append(result)

        report = EvalReport(
            num_samples=len(results),
            avg_faithfulness=float(np.mean([r.faithfulness for r in results])),
            avg_context_relevancy=float(np.mean([r.context_relevancy for r in results])),
            avg_answer_relevancy=float(np.mean([r.answer_relevancy for r in results])),
            avg_recall_at_k=float(np.mean([r.recall_at_k for r in results])),
            results=results,
        )
        return report

    def save_report(self, report: EvalReport, path: str = "eval_report.json"):
        data = report.to_dict()
        data["per_sample"] = [
            {
                "question": r.question,
                "faithfulness": round(r.faithfulness, 4),
                "context_relevancy": round(r.context_relevancy, 4),
                "answer_relevancy": round(r.answer_relevancy, 4),
                "recall_at_k": round(r.recall_at_k, 4),
            }
            for r in report.results
        ]
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        logger.info(f"Report saved to {path}")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run RAG offline evaluation")
    parser.add_argument("--test-file", required=True, help="JSON file with test samples")
    parser.add_argument("--index-path", default="index/", help="Path to saved RAG index")
    parser.add_argument("--output", default="eval_report.json", help="Output report path")
    args = parser.parse_args()

    # Load test data
    with open(args.test_file) as f:
        raw = json.load(f)
    samples = [EvalSample(**s) for s in raw]

    # Load pipeline
    from rag_pipeline import RAGPipeline
    pipeline = RAGPipeline()
    pipeline.load_index(args.index_path)

    def rag_fn(question):
        response = pipeline.query(question)
        passages = [p.document.text for p in response.passages]
        doc_ids = [p.document.doc_id for p in response.passages]
        return response.answer, passages, doc_ids

    evaluator = RAGEvaluator()
    report = evaluator.evaluate_dataset(samples, rag_fn)
    report.print_summary()
    evaluator.save_report(report, args.output)
