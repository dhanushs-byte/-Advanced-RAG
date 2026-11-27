from .config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL

def generate_with_llm(prompt):
    if not LLM_API_KEY:
        return None
    from openai import OpenAI
    client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )
    return response.choices[0].message.content or ""

def grounded_answer(question, chunks, min_score=0.12):
    """LLM answer when configured; otherwise returns a clearly labeled extractive demo response."""
    if not chunks or max(x["score"] for x in chunks) < min_score:
        return "I don't have information about that in the available documents."
    context = "\n".join(
        f"[{x['document']['filename']}, p.{x['document']['page']}] {x['document']['text']}"
        for x in chunks
    )
    prompt = (
        "Answer the question using ONLY the supplied context. Do not use outside knowledge. "
        "If the answer is absent, say exactly: I don't have information about that in the available documents. "
        "Cite every factual claim immediately using [filename, p.N]. Do not invent citations.\n\n"
        f"CONTEXT:\n{context}\n\nQUESTION: {question}"
    )
    answer = generate_with_llm(prompt)
    if answer is not None:
        return answer
    # Offline/demo mode: quote the highest-ranked source, never fabricate a fact.
    doc = chunks[0]["document"]
    return f"{doc['text']} [{doc['filename']}, p.{doc['page']}]"

def prompt_versions(context, question):
    return {
        "basic": f"Answer the question.\nContext:\n{context}\nQuestion: {question}",
        "context_only": f"Answer ONLY from the context. If absent, say you cannot answer.\nContext:\n{context}\nQuestion: {question}",
        "production": (
            "Use ONLY the context. If the answer is not explicitly supported, say "
            "'I don't have information about that in the available documents.' "
            "Cite every factual claim as [filename, p.N]. Never invent sources.\n"
            f"Context:\n{context}\nQuestion: {question}"
        )
    }
