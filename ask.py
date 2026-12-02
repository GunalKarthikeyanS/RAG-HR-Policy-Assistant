"""Ask the handbook a question from the terminal:
    python ask.py "How do I apply for work from home?"
    python ask.py --debug "How do I apply for work from home?"   (also shows retrieval and raw model output)
"""
import sys
import time

from hr_rag import generate as gen
from hr_rag.pipeline import HandbookAssistant

PDF = "YU_Employee_Handbook_AC_March_2022.pdf"

if __name__ == "__main__":
    args = sys.argv[1:]
    debug = "--debug" in args
    question = " ".join(a for a in args if a != "--debug") or "How do I apply for work from home?"

    t = time.perf_counter()
    assistant = HandbookAssistant(PDF)
    print(f"Loaded {len(assistant.chunks)} chunks in {time.perf_counter() - t:.1f}s\n")

    r = assistant.ask(question)
    print("Q:", r["question"])
    print("\nA:", r["answer"])
    print("\nSources:")
    for s in r["sources"]:
        print(f"  [{s['n']}] {s['section']} (p. {s['page']})")
    if r["verification"]:
        v = r["verification"]
        print(f"\nFaithfulness: {v['faithfulness']:.0%} of sentences supported by their source")
        for s in v["sentences"]:
            print(f"  {'OK ' if s['supported'] else 'NO '} {s['entailment']:.2f}  {s['sentence'][:90]}")
    print("\nTimings:", r["timings"])

    if debug:
        print("\n--- Passages given to the model ---")
        for n, p in enumerate(r["retrieved"], start=1):
            print(f"  [{n}] {p['section']} (p. {p['page']})")
        print("\n--- Raw model output ---")
        print(gen.last_raw)
