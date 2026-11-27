import json
from pathlib import Path
from .retrieval import benchmark_reranking
from .metadata_filter import detect_filters
from .citations import validate_citations, sources_list
from .generator import grounded_answer

RANK_QUESTIONS = [
    ("How many casual leaves do employees receive?", "leave_policy.pdf", 4),
    ("How many sick leaves are available?", "leave_policy.pdf", 5),
    ("How many remote work days can employees request?", "remote_work_policy.pdf", 2),
    ("What are the recruitment stages?", "recruitment_process.pdf", 3),
    ("Who can access individual salary information?", "salary_review.pdf", 7),
    ("What authentication is required?", "it_security.pdf", 1),
    ("When should expense claims be submitted?", "expense_policy.pdf", 6),
    ("What was the old 2024 performance review process?", "performance_review.pdf", 2),
    ("When does new employee orientation happen?", "onboarding_guide.pdf", 2),
    ("How many vendor quotations are required?", "procurement_policy.pdf", 4),
    ("What does the benefits guide cover?", "benefits_guide.pdf", 8),
    ("How long are system logs retained?", "data_retention.pdf", 5),
]

def evaluate_ranking(retriever, reranker):
    output = []
    for question, filename, page in RANK_QUESTIONS:
        candidates = retriever.search(question, top_k=50, user_level=3)
        before = next((i + 1 for i, x in enumerate(candidates)
                       if x["document"]["filename"] == filename and x["document"]["page"] == page), None)
        after = reranker.rerank(question, candidates, top_k=5)
        after_rank = next((i + 1 for i, x in enumerate(after)
                           if x["document"]["filename"] == filename and x["document"]["page"] == page), None)
        output.append({"question": question, "rank_before": before, "rank_after_top5": after_rank})
    return output

def run_citation_demo(retriever):
    q = "How many casual leaves do employees receive?"
    hits = retriever.search(q, top_k=5, filters={"department": "HR"}, user_level=1)
    answer = grounded_answer(q, hits)
    return {"question": q, "answer": answer, "validation": validate_citations(answer, hits),
            "sources": sources_list(hits)}

def run_latency_demo(retriever, reranker):
    q = "How many casual leaves do employees receive?"
    candidates = retriever.search(q, top_k=50, user_level=3)
    return benchmark_reranking(q, candidates, reranker)

def save_json(data, filename):
    Path(filename).write_text(json.dumps(data, indent=2), encoding="utf-8")
