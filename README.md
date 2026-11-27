# Week 7 Day 3 — Advanced RAG

This project implements the four tasks from the supplied Week 7 Day 3 PDFs:
1. Cross-encoder reranking: hybrid retrieval top 50, rerank to top 5, compare correct-chunk ranks for 12 questions, and measure 50 vs 20 candidate latency.
2. Metadata filtering: `doc_type`, `department`, `year`, and `confidentiality`; keyword-based automatic department/year detection; confidentiality filtering; access-level enforcement and query filter logging.
3. Citations: source/page formatting, inline citation validation, fake-citation detection, and source list.
4. Hallucination reduction: 10 questions (7 answerable and 3 unanswerable), three prompt versions, manual review, and low-score fallback.

Bonus: access checks are applied before retrieval; filter decisions can be printed by the caller. A production LLM can be configured for generated answers. Without an API key, the project uses an explicitly limited extractive demo answerer.

## 1. Create environment (Windows PowerShell)

```powershell
cd Week7_Day3_RAG
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## 2. Configure optional LLM

```powershell
copy .env.example .env
```

Add your provider API key to `LLM_API_KEY`. The defaults use an OpenRouter-compatible base URL; set `LLM_BASE_URL` and `LLM_MODEL` for your provider. Never commit `.env`.

## 3. Run

```powershell
python main.py
```

The first run downloads the embedding and cross-encoder models and may take several minutes. Model downloads require internet access. The cross-encoder model specified by the assignment is `cross-encoder/ms-marco-MiniLM-L-6-v2`.

## 4. Run tests

```powershell
pytest -q
```

Tests use lightweight lexical retrieval and do not download transformer models.

## 5. Outputs

- `ranking_results.json`: correct chunk rank before and after reranking for 12 questions.
- `hallucination_review.json`: 10 questions, prompt variants, retrieved evidence and production answer.
- Console: top-five results, metadata/access check, citation validation, and rerank latency.

## 6. Important evaluation notes

- The 12 ranking questions are matched to the corresponding source filename and page in the sample corpus. A missing rank means the correct chunk was not in that candidate list or top five.
- Latency is measured on your machine; do not copy example milliseconds from the assignment PDF. Run multiple times and report the observed values. First-run model loading is not included in the per-call reranking timer.
- Task 2 uses access levels: public=0, employee=1, manager=2, HR admin=3. Retrieval filters unauthorized documents before scoring. Do not rely on prompt instructions as access control.
- Task 3 citation validation checks that every parsed `[filename, p.N]` citation matches a retrieved filename/page pair. It cannot prove that the cited source logically supports the sentence; that requires answer-quality review.
- Task 4 requires manual hallucination counting, as stated in the assignment. Open `hallucination_review.json`; for each question, compare the three generated answers against the retrieved context and fill `manual_review` values (`hallucinated`: 0/1, `correct_refusal`: true/false). Do not invent evaluation scores.
- The offline fallback is deliberately extractive and does not demonstrate LLM hallucination rates. Configure an LLM API to compare actual model outputs. Use identical questions and retrieved contexts for fair comparison.
- The low-score threshold in `src/generator.py` is a starting point, not a calibrated confidence score. Tune it using held-out questions.

## 7. Five-line concept explanation

1. A bi-encoder embeds the query and documents separately.
2. It compares vectors efficiently, making it suitable for searching many chunks.
3. A cross-encoder reads the query and each candidate together.
4. It can model token-level interactions and usually improves the ordering of a small candidate set.
5. Cross-encoder scoring is slower, so retrieve broadly first and rerank only the top candidates.

## 8. GitHub submission

```powershell
git init
git add .
git commit -m "Complete Week 7 Day 3 advanced RAG tasks"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/Week7-Day3-RAG.git
git push -u origin main
```

If `origin` already exists, use:
```powershell
git remote set-url origin https://github.com/YOUR-USERNAME/Week7-Day3-RAG.git
git push -u origin main
```

Before pushing, ensure `.env` is ignored and no API key is present in tracked files.
