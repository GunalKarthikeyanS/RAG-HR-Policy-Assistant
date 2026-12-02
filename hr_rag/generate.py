"""Write an answer from the retrieved passages only, with a citation after every sentence.

The model writes plain text with inline citations like [2], and the code turns that into a
structured Answer. Forcing small models to write JSON directly (constrained decoding) made
llama3.2 noticeably worse at reasoning, e.g. returning {"answer": "false"}.
"""
from __future__ import annotations

import re

import ollama
from pydantic import BaseModel

from . import config
from .ingest import Chunk

NOT_FOUND = "The handbook does not cover this. Please contact Human Resources."


class Answer(BaseModel):
    answer: str
    citations: list[int]
    found: bool


SYSTEM = """You are an HR assistant. Answer the employee's question using ONLY the numbered handbook passages.

How to answer:
1. Find every passage that is relevant, even if it uses different words than the question
   (handbooks often use a more formal term for the same thing).
2. Write 2 to 6 sentences. For "how do I" questions, start with what the employee must do,
   then what the supervisor or Human Resources does.
3. Keep who does what exactly as the passages say. Never turn "the supervisor must" into "you must".
4. End every sentence with the number of the passage it comes from, like [2]. Use only numbers
   in the brackets, never letters. Do not start with "According to".
5. Use only facts from the passages. If they do not answer the question, reply with exactly: NOT_FOUND

Format: one fact per sentence, each ending with its passage number, like this:
"<first fact from a passage> [1]. <second fact from a passage> [3]."
"""

def build_prompt(question: str, passages: list[Chunk]) -> str:
    blocks = [f"[{n}] {c.section} (page {c.page})\n{c.text}" for n, c in enumerate(passages, start=1)]
    return "Handbook passages:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}\nAnswer:"

def parse_citations(text: str) -> list[int]:
    """Passage numbers cited in brackets: [2], [1, 3], and variants like [4A] or [4 D]."""
    return [int(n) for group in re.findall(r"\[([\d\s,A-Za-z]{1,12})\]", text)
            for n in re.findall(r"\d+", group)]

last_raw = ""   # the model's raw reply, kept for debugging


# A citation followed by more of the sentence ("entitled to [2] days") means the model put
# citations where the facts should be: the answer is unusable and gets one retry.
MALFORMED = re.compile(
    r"\b(?<!according )(to|of|per|for|than|a|an|the|is|are|be|was|were|accrue|receive|get|take|by|at|least)"
    r"\s+\[[\d\s,]{1,8}\](?!\s*,)"
    r"|\[[\d\s,]{1,8}\]\s+(days?|hours?|weeks?|months?|years?|minutes?|percent|%|dollars?)\b", re.I)
RETRY = ("Your answer put passage numbers where the facts should be. Rewrite it: write the actual "
         "numbers and facts from the passages, and put the passage number only at the end of each "
         "sentence.")
UNRELIABLE = "I couldn't produce a reliable answer for this. Please check the sources below or contact Human Resources."


def _chat(messages: list[dict], model: str | None) -> str:
    response = ollama.chat(
        model=model or config.LLM_MODEL, messages=messages,
        options={"temperature": 0, "num_gpu": config.NUM_GPU, "num_ctx": 4096, "num_predict": 300},
    )
    return response["message"]["content"].strip()


def generate(question: str, passages: list[Chunk], model: str | None = None) -> Answer:
    global last_raw
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": build_prompt(question, passages)}]
    last_raw = text = _chat(messages, model)
    if MALFORMED.search(text):
        messages += [{"role": "assistant", "content": text}, {"role": "user", "content": RETRY}]
        last_raw = text = _chat(messages, model)
        if MALFORMED.search(text):
            return Answer(answer=UNRELIABLE, citations=[], found=False)
    if "NOT_FOUND" in text or not text:
        return Answer(answer=NOT_FOUND, citations=[], found=False)
    # An answer without citations is kept (and checked against all passages), not discarded:
    # small models sometimes answer correctly but forget the [n].
    citations = sorted({n for n in parse_citations(text) if 1 <= n <= len(passages)})
    return Answer(answer=text, citations=citations, found=True)