
import json
import time

from src.store import load_documents
from src.retrieval import HybridRetriever, Reranker
from src.evaluation import RANK_QUESTIONS


def main():
    print("=" * 65)
    print("TASK 1: CROSS-ENCODER RERANKING")
    print("=" * 65)

    documents = load_documents()

    print(f"\nTotal document chunks: {len(documents)}")
    print("\nLoading embedding model...")
    retriever = HybridRetriever(documents)

    print("Loading cross-encoder...")
    reranker = Reranker()

    ranking_results = []

    print("\nRANKING EVALUATION")
    print("-" * 65)

    for question, filename, page in RANK_QUESTIONS:

        candidates = retriever.search(
            question,
            top_k=50,
            user_level=3
        )

        before_rank = next(
            (
                i + 1
                for i, item in enumerate(candidates)
                if item["document"]["filename"] == filename
                and item["document"]["page"] == page
            ),
            None
        )

        start = time.perf_counter()

        reranked = reranker.rerank(
            question,
            candidates,
            top_k=5
        )

        latency = (time.perf_counter() - start) * 1000

        after_rank = next(
            (
                i + 1
                for i, item in enumerate(reranked)
                if item["document"]["filename"] == filename
                and item["document"]["page"] == page
            ),
            None
        )

        ranking_results.append({
            "question": question,
            "rank_before": before_rank,
            "rank_after": after_rank,
            "rerank_latency_ms": round(latency, 2)
        })

        print(f"\nQuestion: {question}")
        print(f"Before reranking: {before_rank}")
        print(f"After reranking: {after_rank}")
        print(f"Latency: {latency:.2f} ms")

    print("\n" + "=" * 65)
    print("LATENCY COMPARISON: 20 vs 50 CANDIDATES")
    print("=" * 65)

    test_question = RANK_QUESTIONS[0][0]

    candidates = retriever.search(
        test_question,
        top_k=50,
        user_level=3
    )

    for count in [20, 50]:
        subset = candidates[:count]

        start = time.perf_counter()

        reranker.rerank(
            test_question,
            subset,
            top_k=5
        )

        elapsed = (time.perf_counter() - start) * 1000

        print(
            f"{count} candidates: "
            f"{len(subset)} actually scored | "
            f"{elapsed:.2f} ms"
        )

    with open(
        "task1_ranking_results.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(ranking_results, file, indent=4)

    print("\nResults saved to task1_ranking_results.json")
    print("\nTASK 1 COMPLETED")


if __name__ == "__main__":
    main()
