# Employee Handbook Assistant

Ask a question about company policy and get an answer taken only from the company's own documents (a PDF handbook or its policy website), with the section and page or link every fact comes from, and an automatic check of each sentence against its source.

Everything runs locally with [Ollama](https://ollama.com), so company documents never leave the machine.

## Example

**Q:** How do I apply for work from home?

**A:** To apply for work from home, you must complete the Flexible Work Arrangement Form to request alternate schedule to accommodate special needs [2]. You will then receive a written copy of the schedule change if your request is approved [2]. Additionally, you must notify your supervisor of any change in circumstances that may require a change or termination of the flexible schedule [2].

**Source [2]:** On the Job > Procedure > Employee, page 15

**Fact-check:** 3 of 3 sentences supported by their cited source, each shown with the exact handbook sentence as evidence.

## What it reads

| Input | How |
|---|---|
| **PDF handbook** | Headings detected from the PDF's fonts, so every passage knows its section path and page. Tables of contents and indexes are skipped. If heading detection loses more than 40% of the text (an unusual layout), it falls back to page-by-page passages. Scanned PDFs without a text layer are rejected with a clear message |
| **Policy web page** | Main content only (menus, headers, footers and scripts removed), split by the page's own headings; lists and tables kept |
| **Policy website from one link** | Optionally reads every page and PDF the start page links to on the same site, e.g. a handbook's cover page plus all of its chapters. Answers link to the exact page (and PDF page) they came from |

## How it works

```
Question
  ├─ hybrid search: BM25 keywords + nomic-embed-text vectors (ChromaDB), reciprocal rank fusion
  ├─ BGE cross-encoder reranker → best 4 passages
  ├─ LLaMA 3.2 (3B, via Ollama) answers with [n] citations, or says the document doesn't cover it
  ├─ broken-answer check: if citations replaced facts ("entitled to [2] days"), one retry, else refuse
  └─ fact-check: each sentence vs 1–3 sentence windows of its cited passage (DeBERTa-v3 NLI)

Answer + sources (page or link) + per-sentence evidence and warnings
```

| Part | Choice | Why |
|---|---|---|
| Search | BM25 + embeddings, fused, then reranked | Finds exact policy names and paraphrases ("work from home" → "telecommuting") |
| Reranker | `BAAI/bge-reranker-base` | The only option that gave the model 100% of the key facts (see results) |
| Answer model | `llama3.2` (3B) | About as accurate as the 8B model in evaluation, about twice as fast on CPU |
| Fact-check | `cross-encoder/nli-deberta-v3-base` on sentence windows | NLI models score poorly on long premises; short windows fix that (as in SummaC) |
| Serving | FastAPI backend + Streamlit frontend | Typed API with interactive docs; the interface only displays results |

Company-specific notes ("HR reminders") are shown separately below answers and never mixed into the handbook answer.

## Evaluation

[`eval/questions.jsonl`](eval/questions.jsonl) holds 48 questions written from a 48-page university employee handbook:

- 42 answerable, each with its correct pages and the key facts a correct answer must contain (every fact was checked against the handbook text)
- 2 of those where the handbook contradicts itself (two phone numbers for HR, two for the IT help desk)
- 6 the handbook cannot answer, where the right response is "not covered"

### Search

Answerable questions, top 4 passages. *Fact coverage* = share of the key facts that appear in the passages given to the model.

| Method | Hit@4 (right page) | MRR@4 | Fact coverage@4 | Seconds/query |
|---|---|---|---|---|
| Keyword (BM25) | 92.9% | 0.833 | 94.4% | 0.00 |
| Vector | 97.6% | 0.925 | 96.0% | 0.04 |
| Hybrid | 95.2% | 0.917 | 96.0% | 0.03 |
| Hybrid + MiniLM reranker | 100.0% | 0.960 | 98.4% | 0.75 |
| **Hybrid + BGE reranker** | **100.0%** | **0.940** | **100.0%** | 4.61 |

### Answers

| Metric | **Final (llama3.2, 3B)** | llama3 (8B), earlier version |
|---|---|---|
| Fully correct (all key facts) | **88.1%** | 88.1% |
| Key facts included | **92.1%** | 90.5% |
| Wrongly refused | 2.4% | 0.0% |
| Unanswerable questions refused | 83.3% | 83.3% |
| Citations pointing to a correct page | 92.7% | 98.8% |
| Sentences confirmed by the fact-check | 82.4% | 93.5% |
| Seconds per question (CPU) | **16.3** | 30.3 |

The 8B model was evaluated on an earlier version of the pipeline and is shown for comparison only. Every version's per-question answers, the model's raw output and the scores are in [`eval/results/`](eval/results/).

### How the results changed across versions (llama3.2)

| Version | Change | Fully correct | Wrongly refused | Unanswerable refused |
|---|---|---|---|---|
| v1 | First complete pipeline | 88.1% | 4.8% | 100% |
| v2 | Kept uncited answers, fact-check fixes, smaller reranker | 90.5% | 0.0% | 83.3% |
| v3 | Neutral prompt example, citation parsing, BGE reranker | 90.5% | 0.0% | 83.3% |
| v4 | Parser fixes + a broken-answer detector that was too broad | 83.3% | 7.1% | 66.7% |
| **Final** | Precise broken-answer detector, v3 prompt restored | **88.1%** | **2.4%** | **83.3%** |

### What the evaluation found

- **The reranker is what makes search reliable.** Combining keyword and vector search without reranking (95.2%) was worse than vector search alone (97.6%); the reranker brought it to 100%.
- **Page-level hit rate hid missing facts.** The smaller MiniLM reranker matched the BGE reranker on finding the right page and scored higher on MRR, yet only BGE gave the model every key fact; MiniLM was dropping the passage with the Flexible Work Arrangement Form. BGE was chosen for completeness at a cost of about 3.5 s per question.
- **Discarding uncited answers caused false refusals.** Treating any answer without a `[n]` citation as "not covered" refused 4.8% of answerable questions; keeping such answers and checking them against all passages fixed it.
- **Forcing JSON output hurt the small model.** With strict JSON output, llama3.2 sometimes returned `{"answer": "false"}`; plain text with parsed citations fixed it.
- **Prompt examples leak into answers.** A concrete example sentence ("…forwards it to Human Resources within five days") reappeared as an invented step in real answers. A placeholder-only example fixed that, but on a second handbook the model once filled the placeholders with citations instead of facts ("entitled to [2] days"). A broken-answer check now catches that and retries once.
- **A safety check can cause regressions.** The first broken-answer detector also flagged correct mid-sentence citations ("12 months [2] and…"), causing false refusals (v4). The final detector was tested against every saved answer from all runs (about 240) before use; it also caught a previously unnoticed half-broken answer ("…is located at [1].").
- **The fact-check needed several fixes, each found by testing:** whole passages as evidence made scores collapse (fixed with short sentence windows); bullet lists were split into fragments; linking words such as "Additionally," and "as stated in [2]" made correct sentences fail; and "p.m." was treated as the end of a sentence.

### Test on a second, unseen document

The system was also tested on a 75-page city government employee handbook it was never tuned for. This exposed a parser bug: its "Table of Contents" heading became the parent of every later section and was then filtered out, so only 5 passages were indexed. After the fix (178 passages), spot checks found: 3 of 6 answerable questions fully correct (jury duty, blood donation, lunch breaks), 1 correct but missing the key number (bereavement days), 2 wrong (a reversed exception for the lateness grace period; the general gift rule applied to lobbyists), and the unanswerable question correctly refused. The fact-check flagged one of the two wrong answers.

## Limitations

- **The small model misreads exceptions and negations** ("everyone except flextime employees" became "no one except…") and can swap similar rules (a parent's bereavement leave answered with the rule for aunts and uncles). The fact-check catches some of these but not all: NLI models are weak on negation and swapped entities.
- **"Faithful" is not "complete":** an answer can be fully supported by the source and still miss the number the question asked for.
- **The fact-check sometimes rejects correct sentences,** so its warnings mean "read the source", not "this is wrong".
- **Small test set:** with 42 answerable questions, one question is worth 2.4 points, and each result comes from a single run; differences of a few points between versions are within run-to-run variation.
- **Web pages:** sites that block automated downloads, require a login, or need JavaScript to display their content cannot be read. Link-following goes one level deep, up to 100 pages.
- **Speed:** about 16 s per question on a laptop CPU (Ollama could not use this machine's AMD GPU). Loading a site with many pages takes a few minutes.

## Run it

**Requirements:** Python 3.12 and [Ollama](https://ollama.com).

```
ollama pull llama3.2
ollama pull nomic-embed-text
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Put a handbook PDF in the project folder named `YU_Employee_Handbook_AC_March_2022.pdf`, or point to any text-based PDF with the `HR_RAG_PDF` environment variable. (The handbook used in development is not included in this repository.) Web pages are loaded from the interface or the API.

**API and web interface** (two terminals):

```
uvicorn api:app --port 8000
streamlit run app.py
```

In the sidebar you can upload a PDF, or paste a policy web page (with or without its linked pages).

API documentation: http://127.0.0.1:8000/docs

| Endpoint | Purpose |
|---|---|
| `GET /health` | Status, loaded document, models in use |
| `POST /handbook` | Upload a handbook (PDF) |
| `POST /handbook/url` | Load a policy web page, optionally with the pages and PDFs it links to |
| `POST /ask` | Ask a question; returns the answer, sources, per-sentence fact-check and timings |

**Terminal:**

```
python ask.py "How do I apply for work from home?"
```

**Evaluation:**

```
python eval/run_eval.py retrieval --k 4
python eval/run_eval.py answers --model llama3.2
python eval/run_eval.py report
```

Settings live in [`hr_rag/config.py`](hr_rag/config.py) and can be overridden with environment variables (`HR_RAG_LLM`, `HR_RAG_EMBED`, `HR_RAG_RERANKER`, `HR_RAG_NUM_GPU`).

## Project structure

```
├── api.py              FastAPI backend
├── app.py              Streamlit interface (calls the API)
├── ask.py              command-line questions
├── hr_rag/
│   ├── ingest.py       PDFs and web pages → passages with section and page or link
│   ├── search.py       BM25, embeddings (ChromaDB), fusion, reranking
│   ├── generate.py     answer with citations, broken-answer check
│   ├── verify.py       sentence-level NLI fact-check
│   ├── pipeline.py     retrieve → answer → verify, with timings
│   └── config.py       settings
├── eval/
│   ├── questions.jsonl 48 evaluation questions
│   ├── run_eval.py     search and answer evaluation, re-scoring, report
│   └── results/        scores, per-question answers, summary
└── legacy/             the original version
```

## History

The original version (in [`legacy/`](legacy/)) was a team project: a Streamlit app using LangChain, with an LLM "critic" that rewrote answers and an NLI check. Reviewing it showed that the critic never received the handbook text, the configured company rules added facts the handbook doesn't contain, and the NLI check read only the first 512 tokens of its evidence. This version was rebuilt from scratch, with an evaluation set to measure each change.
