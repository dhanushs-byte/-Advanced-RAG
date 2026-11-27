
import re

DEPARTMENT_KEYWORDS = {
    "HR": [
        "leave", "salary", "recruitment",
        "employee", "onboarding", "benefit",
        "performance", "remote work"
    ],
    "IT": [
        "password", "security", "system",
        "software", "log", "authentication"
    ],
    "Finance": [
        "expense", "reimbursement",
        "purchase", "vendor", "budget",
        "quotation"
    ]
}


def detect_filters(question):

    question = question.lower()
    filters = {}

    # Detect department
    for department, keywords in DEPARTMENT_KEYWORDS.items():

        if any(word in question for word in keywords):
            filters["department"] = department
            break

    # Detect year
    year = re.search(r"\b(20\d{2})\b", question)

    if year:
        filters["year_gte"] = int(year.group(1))

    # Detect document type
    if "policy" in question:
        filters["doc_type"] = "policy"

    return filters


def can_access(document, user_level):

    return (
        int(document.get("access_level", 0))
        <= int(user_level)
    )


def validate_document_metadata(document):

    required = [
        "doc_type",
        "department",
        "year",
        "confidentiality"
    ]

    return all(
        field in document
        for field in required
    )


def detect_filters(question):
    q = question.lower()
    filters = {}
    for department, words in DEPARTMENT_KEYWORDS.items():
        if any(word in q for word in words):
            filters["department"] = department
            break
    year_match = re.search(r"\b(20\d{2})\b", q)
    if year_match:
        filters["year_gte"] = int(year_match.group(1))
    if "policy" in q:
        filters["doc_type"] = "policy"
    return filters

def can_access(document, user_level):
    return int(document.get("access_level", 0)) <= int(user_level)
