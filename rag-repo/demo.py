"""
Quick Demo — Run the full RAG pipeline end-to-end without vLLM.
Shows retrieval + reranking + prompt generation with sample documents.

Author: Haseeb Ahmad | DOI: https://doi.org/10.5281/zenodo.17195112
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from rag_pipeline import RAGPipeline

# ---------------------------------------------------------------------------
# Sample corpus (replace with your own documents)
# ---------------------------------------------------------------------------

SAMPLE_DOCS = [
    {
        "source": "Product FAQ",
        "url": "https://example.com/faq",
        "section": "Billing",
        "text": (
            "Our Pro plan costs $49/month and includes unlimited API calls, "
            "priority support, and access to all premium features. "
            "The Free plan includes 1,000 API calls per month at no cost. "
            "Billing is processed on the 1st of each month via Stripe."
        ),
    },
    {
        "source": "Refund Policy",
        "url": "https://example.com/refund",
        "section": "Policies",
        "text": (
            "We offer a 14-day money-back guarantee for all paid plans. "
            "To request a refund, contact support@example.com within 14 days of purchase. "
            "Refunds are processed within 5–7 business days to the original payment method."
        ),
    },
    {
        "source": "Getting Started Guide",
        "url": "https://example.com/start",
        "section": "Setup",
        "text": (
            "To get started, sign up at app.example.com and verify your email. "
            "Then generate your API key from the dashboard under Settings > API Keys. "
            "Install our Python SDK: pip install exampleai. "
            "Set the environment variable EXAMPLE_API_KEY=your_key_here."
        ),
    },
    {
        "source": "SLA & Uptime",
        "url": "https://example.com/sla",
        "section": "Enterprise",
        "text": (
            "Enterprise plans include a 99.9% uptime SLA with dedicated support. "
            "Downtime credits are applied automatically if uptime falls below the SLA threshold. "
            "Status updates are published at status.example.com in real time."
        ),
    },
]

# ---------------------------------------------------------------------------
# Test questions
# ---------------------------------------------------------------------------

QUESTIONS = [
    "How much does the Pro plan cost?",
    "Can I get a refund if I'm not satisfied?",
    "How do I set up my API key?",
    "What is your uptime guarantee for enterprise customers?",
]


def main():
    print("\n" + "=" * 60)
    print("  Enterprise RAG Demo — Haseeb Ahmad")
    print("  DOI: https://doi.org/10.5281/zenodo.17195112")
    print("=" * 60)

    # Initialize pipeline
    pipeline = RAGPipeline(
        dense_model="BAAI/bge-m3",
        reranker_model="cross-encoder/ms-marco-MiniLM-L-6-v2",
        top_k=10,   # small corpus → lower top_k
        top_m=3,
        chunk_size=100,
        overlap=20,
    )

    # Ingest documents
    print("\n[1] Ingesting documents...")
    pipeline.ingest(SAMPLE_DOCS)

    # Run queries
    print("\n[2] Running queries...\n")
    for question in QUESTIONS:
        print(f"Q: {question}")
        response = pipeline.query(question)

        print(f"   Top passage: {response.passages[0].document.text[:120]}...")
        print(f"   Source:      {response.passages[0].document.source}")
        print(f"   URL:         {response.passages[0].document.url}")
        print(f"   Score:       {response.passages[0].score:.4f}")
        print(f"   (Connect vLLM to get generated answers)")
        print()

    # Save index
    print("[3] Saving index to disk...")
    pipeline.save_index("index/")
    print("    Saved to index/faiss.index + index/metadata.json")

    print("\n✅ Demo complete! Connect vLLM (see README) for full answer generation.\n")


if __name__ == "__main__":
    main()
