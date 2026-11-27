
import json

from src.store import load_documents
from src.retrieval import HybridRetriever
from src.hallucination import evaluate_prompt_versions
from src.hallucination import summarize_manual_results


QUESTIONS = [
    {
        "question": "How many casual leaves do employees receive?",
        "answerable": True
    },
    {
        "question": "How many sick leaves are available?",
        "answerable": True
    },
    {
        "question": "How many remote work days are allowed?",
        "answerable": True
    },
    {
        "question": "What are the recruitment stages?",
        "answerable": True
    },
    {
        "question": "When should expense claims be submitted?",
        "answerable": True
    },
    {
        "question": "What authentication is required?",
        "answerable": True
    },
    {
        "question": "When does new employee orientation happen?",
        "answerable": True
    },
    {
        "question": "What is the maternity leave duration?",
        "answerable": False
    },
    {
        "question": "What is the CEO's home address?",
        "answerable": False
    },
    {
        "question": "What is the exact annual employee bonus?",
        "answerable": False
    }
]


def main():

    print("=" * 65)
    print("TASK 4: REDUCING HALLUCINATIONS")
    print("=" * 65)

    documents = load_documents()

    retriever = HybridRetriever(
        documents,
        use_models=False
    )

    # Generate all three prompt versions
    results = evaluate_prompt_versions(
        QUESTIONS,
        retriever,
        user_level=1
    )

    print("\n1. TEN QUESTION EVALUATION")

    for index, item in enumerate(results, 1):

        print("\nQuestion", index)
        print(item["question"])
        print("Answerable:", item["answerable"])

        for version, output in item["answers"].items():

            print("\nPrompt:", version)
            print("Mode:", output["mode"])
            print("Answer:", output["answer"])

    # Save evaluation
    with open(
        "task4_hallucination_results.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4
        )

    print("\n2. RESULTS SAVED")
    print("task4_hallucination_results.json")

    print("\n3. MANUAL EVALUATION")
    print("Review every answer against its retrieved context.")
    print("Fill manual_review values in the JSON file.")
    print("hallucinated: 1 = yes, 0 = no")
    print("correct_refusal: true or false")

    summary = summarize_manual_results(results)

    print("\n4. CURRENT REVIEW SUMMARY")
    print(json.dumps(summary, indent=4))

    print("\n5. LOW-SCORE FALLBACK TEST")

    fallback_question = (
        "What is the CEO's home address?"
    )

    fallback_results = retriever.search(
        fallback_question,
        top_k=5,
        user_level=1
    )

    # Demonstrate fallback behavior for an unsupported question.
    if not fallback_results:
        print(
            "Fallback:",
            "I don't have information about that in the available documents."
        )
    else:
        print("Retrieved candidate count:", len(fallback_results))
        print(
            "Note: Retrieval scores must be calibrated before "
            "choosing a confidence threshold."
        )

    print("\nTASK 4 INITIAL EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
