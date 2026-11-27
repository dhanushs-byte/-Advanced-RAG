from src.store import load_documents
from src.metadata_filter import detect_filters, can_access
from src.citations import validate_citations, sources_list
from src.retrieval import HybridRetriever, Reranker

def test_department_and_year_detection():
    assert detect_filters("Show HR leave policy for 2026") == {
        "department": "HR", "year_gte": 2026, "doc_type": "policy"
    }

def test_access_control():
    doc = {"access_level": 3}
    assert can_access(doc, 3)
    assert not can_access(doc, 1)

def test_fake_citation_detection():
    docs = load_documents()
    retrieved = [{"document": docs[0]}]
    result = validate_citations("12 casual leaves [leave_policy.pdf, p.4]. [fake.pdf, p.9]", retrieved)
    assert result["all_valid"] is False
    assert result["fake_citations"] == ["[fake.pdf, p.9]"]

def test_sources_are_deduplicated():
    docs = load_documents()
    assert len(sources_list([{"document": docs[0]}, {"document": docs[0]}])) == 1

def test_retriever_respects_access_level():
    retriever = HybridRetriever(load_documents(), use_models=False)
    hits = retriever.search("individual salary compensation", top_k=50, user_level=1)
    assert all(x["document"]["access_level"] <= 1 for x in hits)

def test_reranker_returns_top_k():
    docs = load_documents()
    retriever = HybridRetriever(docs, use_models=False)
    candidates = retriever.search("casual leave", top_k=10, user_level=3)
    assert len(Reranker(use_model=False).rerank("casual leave", candidates, top_k=5)) <= 5
