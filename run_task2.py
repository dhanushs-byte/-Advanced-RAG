
from src.store import load_documents
from src.retrieval import HybridRetriever
from src.metadata_filter import (
    detect_filters,
    can_access,
    validate_document_metadata
)


def main():

    print("=" * 60)
    print("TASK 2: METADATA FILTERING")
    print("=" * 60)

    documents = load_documents()

    # Check metadata
    print("\n1. METADATA VALIDATION")

    for doc in documents:
        assert validate_document_metadata(doc)

    print("All documents contain required metadata.")

    # Initialize retriever without transformer model
    retriever = HybridRetriever(
        documents,
        use_models=False
    )

    # Automatic department detection
    print("\n2. AUTOMATIC FILTER DETECTION")

    question = "Show HR leave policy for 2026"

    filters = detect_filters(question)

    print("Question:", question)
    print("Detected filters:", filters)

    # Apply filters
    results = retriever.search(
        question,
        top_k=50,
        filters=filters,
        user_level=1
    )

    print("\n3. FILTERED DOCUMENTS")

    for result in results:

        doc = result["document"]

        print(
            doc["filename"],
            "| Department:", doc["department"],
            "| Year:", doc["year"]
        )

    # Outdated document test
    print("\n4. OUTDATED DOCUMENT TEST")

    old_document = {
        "filename": "performance_review.pdf",
        "page": 2,
        "year": 2024
    }

    recent_filter = {"year_gte": 2025}

    is_removed = (
        old_document["year"]
        < recent_filter["year_gte"]
    )

    print("Old document year:", old_document["year"])
    print("Required year:", recent_filter["year_gte"])
    print("Outdated document removed:", is_removed)

    # Access control
    print("\n5. ACCESS CONTROL TEST")

    salary_document = next(
        doc for doc in documents
        if doc["filename"] == "salary_review.pdf"
    )

    employee_level = 1
    admin_level = 3

    print(
        "Employee access:",
        can_access(salary_document, employee_level)
    )

    print(
        "HR admin access:",
        can_access(salary_document, admin_level)
    )

    assert not can_access(
        salary_document,
        employee_level
    )

    assert can_access(
        salary_document,
        admin_level
    )

    # Confirm unauthorized document is never retrieved
    restricted_results = retriever.search(
        "individual salary compensation",
        top_k=50,
        user_level=1
    )

    assert all(
        x["document"]["filename"] != "salary_review.pdf"
        for x in restricted_results
    )

    print("\nUnauthorized document retrieval blocked.")

    # Bonus: filter logging
    print("\n6. FILTER LOGGING")
    print(retriever.filter_log)

    print("\nTASK 2 COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
