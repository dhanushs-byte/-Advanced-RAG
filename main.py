import json
from pathlib import Path
from src.store import load_documents
from src.retrieval import HybridRetriever, Reranker
from src.metadata_filter import detect_filters
from src.evaluation import evaluate_ranking, run_citation_demo, run_latency_demo, save_json
from src.hallucination import evaluate_prompt_versions

def main():
    docs = load_documents()
    print(f"Loaded {len(docs)} document chunks.")
    print("Loading embedding and cross-encoder models (first run downloads models)...")
    retriever = HybridRetriever(docs)
    reranker = Reranker()

    question = "What is the HR leave policy in 2026?"
    filters = detect_filters(question)
    hits = retriever.search(question, top_k=50, filters=filters, user_level=1)
    top5 = reranker.rerank(question, hits, top_k=5)
    print("\\nTASK 1 - CROSS-ENCODER TOP 5")
    for i, item in enumerate(top5, 1):
        d = item["document"]
        print(f"{i}. {d['filename']} p.{d['page']} | score={item['rerank_score']:.4f}")

    print("\\nTASK 2 - METADATA FILTERING")
    print("Detected filters:", filters)
    print("Retrieved departments:", sorted({x["document"]["department"] for x in hits}))
    print("Filter log entry:", retriever.filter_log[-1])
    print("Access check: confidential HR salary document is not returned to employee-level user:",
          all(x["document"]["filename"] != "salary_review.pdf" for x in retriever.search(
              "individual salary compensation", top_k=50, user_level=1)))

    print("\\nTASK 3 - CITATION VALIDATION")
    citation_result = run_citation_demo(retriever)
    print(json.dumps(citation_result, indent=2))

    print("\\nRERANK LATENCY (milliseconds)")
    print(run_latency_demo(retriever, reranker))

    ranking = evaluate_ranking(retriever, reranker)
    save_json(ranking, "ranking_results.json")
    print("\\n12-question ranking evaluation saved to ranking_results.json")
    print("Ranking rows:", json.dumps(ranking, indent=2))

    questions = [
        {"question": "How many casual leaves are provided each year?", "answerable": True},
        {"question": "How many sick leaves are provided each year?", "answerable": True},
        {"question": "How many remote work days may be requested?", "answerable": True},
        {"question": "What are the recruitment stages?", "answerable": True},
        {"question": "When must expense claims be submitted?", "answerable": True},
        {"question": "What security authentication is required?", "answerable": True},
        {"question": "When does employee orientation happen?", "answerable": True},
        {"question": "What is the company's maternity leave duration?", "answerable": False},
        {"question": "What is the CEO's home address?", "answerable": False},
        {"question": "What is the exact annual bonus amount for every employee?", "answerable": False},
    ]
    rows = evaluate_prompt_versions(questions, retriever, user_level=1)
    save_json(rows, "hallucination_review.json")
    print("\\nTASK 4 - 10-QUESTION PROMPT REVIEW")
    print("Saved prompt variants, retrieved evidence and production answers to hallucination_review.json")
    print("Manually review the answers and fill the review columns before reporting hallucination counts.")
    print("\\nDone. See README.md for interpretation and test instructions.")

if __name__ == "__main__":
    main()
