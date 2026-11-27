
from src.store import load_documents, format_chunk
from src.retrieval import HybridRetriever
from src.citations import (
    build_context,
    validate_citations,
    sources_list
)
from src.generator import grounded_answer


def main():

    print("=" * 60)
    print("TASK 3: CITATIONS IN THE PROMPT")
    print("=" * 60)

    documents = load_documents()

    retriever = HybridRetriever(
        documents,
        use_models=False
    )

    question = "How many casual leaves do employees receive?"

    # Step 1: Retrieve relevant documents
    print("\n1. RETRIEVING DOCUMENTS")

    results = retriever.search(
        question,
        top_k=5,
        filters={"department": "HR"},
        user_level=1
    )

    print("Question:", question)
    print("Retrieved chunks:", len(results))

    # Step 2: Format context
    print("\n2. FORMATTED CONTEXT")

    context = build_context(results)

    print(context)

    # Step 3: Generate grounded answer
    print("\n3. GROUNDED ANSWER")

    answer = grounded_answer(
        question,
        results
    )

    print(answer)

    # Step 4: Validate citations
    print("\n4. CITATION VALIDATION")

    validation = validate_citations(
        answer,
        results
    )

    print("All citations valid:", validation["all_valid"])

    print("Citation details:")

    for citation in validation["citations"]:
        print(citation)

    print("Fake citations:", validation["fake_citations"])

    # Step 5: Test fake citation
    print("\n5. FAKE CITATION TEST")

    fake_answer = (
        "Employees receive 12 casual leaves "
        "[fake_policy.pdf, p.99]."
    )

    fake_validation = validate_citations(
        fake_answer,
        results
    )

    print("Fake citation detected:")
    print(fake_validation["fake_citations"])

    assert not fake_validation["all_valid"]

    # Step 6: Generate sources list
    print("\n6. SOURCES LIST")

    sources = sources_list(results)

    for source in sources:
        print(
            source["filename"],
            "| Page:",
            source["page"]
        )

    assert validation["all_valid"]

    print("\nTASK 3 COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
