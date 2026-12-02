"""Evaluate the handbook assistant on eval/questions.jsonl.

    python eval/run_eval.py retrieval                  compare search methods (no LLM, a few minutes)
    python eval/run_eval.py answers --model llama3.2   run the full pipeline on every question
    python eval/run_eval.py report                     print the summary tables from saved results

Answer runs save after every question, so an interrupted run continues where it stopped.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hr_rag import config                          # noqa: E402
from hr_rag.pipeline import HandbookAssistant      # noqa: E402

PDF = ROOT / "YU_Employee_Handbook_AC_March_2022.pdf"
QUESTIONS = ROOT / "eval" / "questions.jsonl"
RESULTS = ROOT / "eval" / "results"
MODES = ["keyword", "vector", "hybrid", "hybrid+rerank-mini", "hybrid+rerank"]


def load_questions():
    return [json.loads(l) for l in QUESTIONS.read_text(encoding="utf-8").splitlines() if l.strip()]


def _norm(text: str) -> str:
    return text.replace("’", "'").replace("–", "-").replace("—", "-").lower()


def fact_recall(answer: str, facts: list[str]) -> float:
    if not facts:
        return 1.0
    return sum(bool(re.search(f, _norm(answer), re.I)) for f in facts) / len(facts)


# ---------------------------------------------------------------- retrieval
def run_retrieval(k: int):
    """Hit@k: a passage from a correct PAGE was retrieved (coarse: a page can hold several passages).
    Fact coverage@k: share of the answer's key facts that appear in the retrieved text (stricter:
    it shows whether the model was actually given what it needs to answer completely)."""
    assistant = HandbookAssistant(PDF)
    qs = [q for q in load_questions() if q["pages"]]
    rows = []
    for mode in MODES:
        hits, rr, cover, times = [], [], [], []
        for q in qs:
            t = time.perf_counter()
            ids = assistant.index.retrieve(q["question"], mode, k=k)
            times.append(time.perf_counter() - t)
            ranks = [r for r, i in enumerate(ids, start=1) if set(assistant.chunks[i].pages) & set(q["pages"])]
            hits.append(bool(ranks))
            rr.append(1 / ranks[0] if ranks else 0.0)
            cover.append(fact_recall(" ".join(assistant.chunks[i].text for i in ids), q["facts"]))
        rows.append({"mode": mode, "k": k, "hit": sum(hits) / len(hits), "mrr": sum(rr) / len(rr),
                     "fact_coverage": sum(cover) / len(cover),
                     "seconds": statistics.mean(times), "n": len(qs)})
        print(f"{mode:20s} k={k}  hit {rows[-1]['hit']:.1%}  MRR {rows[-1]['mrr']:.3f}  "
              f"fact coverage {rows[-1]['fact_coverage']:.1%}  {rows[-1]['seconds']:.2f}s/query")
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"retrieval_k{k}.json").write_text(json.dumps(rows, indent=1))


# ---------------------------------------------------------------- answers
def run_answers(model: str):
    assistant = HandbookAssistant(PDF)
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"answers_{model.replace(':', '_')}.jsonl"
    done = {json.loads(l)["id"] for l in out.read_text(encoding="utf-8").splitlines()} if out.exists() else set()
    qs = [q for q in load_questions() if q["id"] not in done]
    print(f"{len(done)} already done, {len(qs)} to go (model: {model})")

    for n, q in enumerate(qs, start=1):
        t = time.perf_counter()
        r = assistant.ask(q["question"], model=model)
        seconds = time.perf_counter() - t
        cited_pages = [set(s["pages"]) for s in r["sources"]]
        row = {
            "id": q["id"], "type": q["type"], "question": q["question"], "answer": r["answer"],
            "found": r["found"],
            "cited": r["cited"],
            "raw": r["raw"],
            "fact_recall": fact_recall(r["answer"], q["facts"]) if r["found"] else 0.0,
            "citation_precision": (sum(bool(p & set(q["pages"])) for p in cited_pages) / len(cited_pages))
                                  if cited_pages and q["pages"] else None,
            "retrieved_gold": any(set(x["pages"]) & set(q["pages"]) for x in r["retrieved"]) if q["pages"] else None,
            "faithfulness": r["verification"]["faithfulness"] if r["verification"] else None,
            "seconds": round(seconds, 1),
        }
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        if q["type"] == "unanswerable":
            status = "refused  OK" if not r["found"] else "ANSWERED  X"
        elif not r["found"]:
            status = "REFUSED  X"
        else:
            status = f"facts {row['fact_recall']:.0%}" + ("" if r["cited"] else " (uncited)")
        print(f"[{n}/{len(qs)}] {q['id']:26s} {status:12s} {seconds:5.1f}s")


# ---------------------------------------------------------------- rescore
def rescore(model: str):
    """Re-run only the fact-check on saved answers (same answers, same passages, new checker)."""
    from hr_rag.generate import parse_citations
    from hr_rag.verify import verify

    assistant = HandbookAssistant(PDF)
    path = RESULTS / f"answers_{model.replace(':', '_')}.jsonl"
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    for n, row in enumerate(rows, start=1):
        if not row["found"]:
            continue
        ids = assistant.index.retrieve(row["question"], "hybrid+rerank")
        passages = [assistant.chunks[i] for i in sorted(ids)]
        cites = sorted({c for c in parse_citations(row["answer"]) if 1 <= c <= len(passages)})
        old = row["faithfulness"]
        row["faithfulness"] = verify(row["answer"], passages, cites)["faithfulness"]
        print(f"[{n}/{len(rows)}] {row['id']:26s} faithfulness {old} -> {row['faithfulness']}")
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

# ---------------------------------------------------------------- report
def summarize(rows):
    ans = [r for r in rows if r["type"] != "unanswerable"]
    una = [r for r in rows if r["type"] == "unanswerable"]
    answered = [r for r in ans if r["found"]]
    mean = lambda xs: statistics.mean(xs) if xs else float("nan")
    return {
        "questions": len(rows),
        "fact recall": mean([r["fact_recall"] for r in ans]),
        "fully correct": mean([r["fact_recall"] == 1.0 for r in ans]),
        "wrongly refused": mean([not r["found"] for r in ans]),
        "answered without citation": mean([not r.get("cited", True) for r in answered]),
        "correctly refused (unanswerable)": mean([not r["found"] for r in una]),
        "citation precision": mean([r["citation_precision"] for r in answered if r["citation_precision"] is not None]),
        "faithfulness (NLI)": mean([r["faithfulness"] for r in answered if r["faithfulness"] is not None]),
        "seconds per question": mean([r["seconds"] for r in rows]),
    }


def report():
    lines = []
    ret_files = sorted(RESULTS.glob("retrieval_k*.json"))
    if ret_files:
        lines += ["## Retrieval (answerable questions)", "",
                  "| Method | k | Hit@k | MRR@k | Fact coverage@k | Seconds/query |",
                  "|---|---|---|---|---|---|"]
        for f in ret_files:
            for r in json.loads(f.read_text()):
                lines.append(f"| {r['mode']} | {r['k']} | {r['hit']:.1%} | {r['mrr']:.3f} | "
                             f"{r['fact_coverage']:.1%} | {r['seconds']:.2f} |")
        lines.append("")
    files = sorted(RESULTS.glob("answers_*.jsonl"))
    if files:
        summaries = {}
        for f in files:
            rows = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
            summaries[f.stem.removeprefix("answers_")] = summarize(rows)
        names = list(summaries)
        lines += ["## Answers (full pipeline)", "", "| Metric | " + " | ".join(names) + " |",
                  "|---|" + "---|" * len(names)]
        for metric in next(iter(summaries.values())):
            vals = []
            for n in names:
                v = summaries[n][metric]
                vals.append(f"{v:.0f}" if metric == "questions" else
                            f"{v:.1f}" if metric == "seconds per question" else f"{v:.1%}")
            lines.append(f"| {metric} | " + " | ".join(vals) + " |")
        lines.append("")
        for f in files:
            rows = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
            misses = [r for r in rows if (r["type"] == "unanswerable") == r["found"] or
                      (r["type"] != "unanswerable" and r["fact_recall"] < 1)]
            lines += [f"### Needs review: {f.stem.removeprefix('answers_')} ({len(misses)})", ""]
            lines += [f"- `{r['id']}`: " + ("answered an unanswerable question" if r["type"] == "unanswerable"
                      else "refused" if not r["found"] else f"facts {r['fact_recall']:.0%}") for r in misses]
            lines.append("")
    text = "\n".join(lines) or "No results yet."
    print(text)
    (RESULTS / "summary.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["retrieval", "answers", "rescore", "report"])
    ap.add_argument("--model", default=config.LLM_MODEL)
    ap.add_argument("--k", type=int, default=config.TOP_K, help="passages retrieved (retrieval only)")
    a = ap.parse_args()
    {"retrieval": lambda: run_retrieval(a.k), "answers": lambda: run_answers(a.model),
     "rescore": lambda: rescore(a.model), "report": report}[a.command]()