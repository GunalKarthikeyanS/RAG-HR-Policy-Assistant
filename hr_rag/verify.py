"""Check every sentence of the answer against the passages it cites (natural language inference).

NLI models are trained on short premises (one or two sentences). Given a whole 200-word passage as
the premise, their entailment scores collapse even for a sentence copied word for word from it.
So, like SummaC (Laban et al., 2022), each answer sentence is compared against small windows of
1-3 consecutive sentences from the cited passage, and the best-matching window is kept as evidence.
"""
from __future__ import annotations

import re

import numpy as np
from sentence_transformers import CrossEncoder

from . import config
from .ingest import Chunk

_nli = None


def _model():
    global _nli
    if _nli is None:
        _nli = CrossEncoder(config.NLI_MODEL, device="cpu")
    return _nli


def _entailment_index() -> int:
    labels = {v.lower(): int(k) for k, v in _model().model.config.id2label.items()}
    return labels["entailment"]


_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+|\s*•\s*")

# The handbook speaks about "the employee"; answers speak to "you". Rewrite the answer sentence
# into the handbook's point of view for the check only (the answer shown to users is unchanged).
_PRONOUNS = [(r"\byou are\b", "the employee is"), (r"\byou were\b", "the employee was"),
             (r"\byou have\b", "the employee has"), (r"\byou do not\b", "the employee does not"),
             (r"\byourself\b", "themselves"), (r"\byour\b", "the employee's"), (r"\byou\b", "the employee")]


def _third_person(sentence: str) -> str:
    for pattern, replacement in _PRONOUNS:
        sentence = re.sub(pattern, replacement, sentence, flags=re.I)
    return sentence

# Words that link sentences ("Additionally,") carry no facts but make NLI reject correct claims,
# and a leading purpose clause ("To apply for work from home,") only restates the question.
_CONNECTIVE = re.compile(r"^(additionally|also|in addition|furthermore|moreover|then|next|finally|"
                         r"however|first|second|third|lastly)\b,?\s*", re.I)
_PURPOSE = re.compile(r"^to [^,]{3,80},\s*", re.I)


def _claim(sentence: str) -> str:
    """The factual claim to check, in the handbook's point of view."""
    s = _PURPOSE.sub("", _CONNECTIVE.sub("", sentence))
    s = _third_person(s)
    return s[:1].upper() + s[1:]

_LEAD_IN = re.compile(r"^(according to|as stated in|based on|per)\b[^,]{0,80},\s*", re.I)

# "..., as stated in [2] and [3]." leaves "as stated in and." once the citations are removed
_TRAILING_REF = re.compile(r",?\s*\b(as (?:stated|described|noted|outlined|explained|mentioned|shown) in"
                           r"|as per|according to|see|per)\b(?:\s+and)?\s*(?=[.!?]?$)", re.I)

# Abbreviations whose periods do not end a sentence ("12:00 p.m. and 2:00 p.m.", "e.g.")
_ABBREV = re.compile(r"\b(a\.m|p\.m|e\.g|i\.e|etc|vs|no|dr|mr|mrs|ms|u\.s)\.", re.I)
_DOT = "\u2024"   # one-dot leader: looks like a period, but the splitters ignore it


def _protect(text: str) -> str:
    return _ABBREV.sub(lambda m: m.group(0).replace(".", _DOT), text)


def _restore(text: str) -> str:
    return text.replace(_DOT, ".")

def _answer_sentences(answer: str) -> list[tuple[str, list[int]]]:
    """Split the answer into sentences, each with the passage numbers it cites.
    Lead-ins like "According to [1]," and bullet lists are normalised first."""
    answer = _protect(_LEAD_IN.sub("", answer.strip()))
    answer = re.sub(r"\s*•\s*", ", ", answer)
    out = []
    for s in re.split(r"(?<=[.!?\]])\s+|\n+", answer):
        cites = [int(n) for g in re.findall(r"\[([\d\s,A-Za-z]{1,12})\]", s) for n in re.findall(r"\d+", g)]
        clean = re.sub(r"\s*\[[^\]]{1,12}\]", "", s)
        clean = _TRAILING_REF.sub("", _LEAD_IN.sub("", clean)).strip(" -*,:")
        clean = re.sub(r":\s*,", ":", clean)
        if len(clean.split()) >= 3:
            out.append((_restore(clean[0].upper() + clean[1:]), cites))
    return out


def _windows(text: str, max_size: int = 3) -> list[str]:
    """All runs of 1..max_size consecutive sentences in a passage. Short pieces without a final
    period (bullet items like "Dental") are joined to the piece before them, so lists stay together."""
    sents = []
    for s in (_restore(x.strip()) for x in _SPLIT.split(_protect(text))):
        if not s:
            continue
        if sents and len(s.split()) < 8 and not s.endswith((".", "!", "?")):
            sents[-1] += (" " if sents[-1].endswith(":") else ", ") + s
        else:
            sents.append(s)
    wins = [" ".join(sents[i:i + size])
            for size in range(1, max_size + 1) for i in range(len(sents) - size + 1)]
    return wins or [text]


def verify(answer: str, passages: list[Chunk], cited: list[int]) -> dict:
    """Share of answer sentences supported by their cited passages, with the supporting evidence."""
    ent = _entailment_index()
    results = []
    for sentence, cites in _answer_sentences(answer):
        sources = [n for n in (cites or cited or range(1, len(passages) + 1))
                   if 1 <= n <= len(passages)]
        # prefix the section title so bullets like "Completes the form..." keep their subject
        windows = [(n, f"{passages[n - 1].section.split(' > ')[-1]}: {w}")
                   for n in sources for w in _windows(passages[n - 1].text)]
        if not windows:
            results.append({"sentence": sentence, "supported": False, "entailment": 0.0,
                            "evidence": None})
            continue
        hypothesis = _claim(sentence)
        logits = np.array(_model().predict([(w, hypothesis) for _, w in windows]))
        probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
        best = int(probs[:, ent].argmax())
        score = float(probs[best, ent])
        results.append({"sentence": sentence, "supported": score >= config.SUPPORT_THRESHOLD,
                        "entailment": round(score, 3),
                        "evidence": {"passage": windows[best][0], "text": windows[best][1]}})
    supported = sum(r["supported"] for r in results)
    return {"faithfulness": round(supported / len(results), 3) if results else 1.0,
            "sentences": results}
