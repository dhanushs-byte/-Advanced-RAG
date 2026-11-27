from .generator import prompt_versions, generate_with_llm, grounded_answer
from .citations import build_context

def evaluate_prompt_versions(questions, retriever, user_level=1):
    """Generate three prompt-version outputs when an API is configured.

    Offline mode records a clearly labeled extractive fallback; it cannot be used
    to claim measured LLM hallucination reduction.
    """
    rows = []
    for q in questions:
        hits = retriever.search(q["question"], top_k=5, user_level=user_level)
        context = build_context(hits)
        prompts = prompt_versions(context, q["question"])
        answers = {}
        for version, prompt in prompts.items():
            response = generate_with_llm(prompt)
            if response is None:
                response = grounded_answer(q["question"], hits)
                mode = "offline_extract_only"
            else:
                mode = "llm"
            answers[version] = {"answer": response, "mode": mode}
        rows.append({
            "question": q["question"],
            "answerable": q["answerable"],
            "retrieved_context": context,
            "answers": answers,
            "manual_review": {
                "basic": {"hallucinated": None, "correct_refusal": None},
                "context_only": {"hallucinated": None, "correct_refusal": None},
                "production": {"hallucinated": None, "correct_refusal": None}
            }
        })
    return rows

def summarize_manual_results(rows):
    """After manual review, replace null values in manual_review with 0/1 or booleans."""
    summary = {}
    for version in ("basic", "context_only", "production"):
        reviewed = [r for r in rows if r["manual_review"][version]["hallucinated"] is not None]
        summary[version] = {
            "hallucinated_answers": sum(int(r["manual_review"][version]["hallucinated"]) for r in reviewed),
            "correct_refusals": sum(bool(r["manual_review"][version]["correct_refusal"]) for r in reviewed),
            "reviewed_questions": len(reviewed)
        }
    return summary
