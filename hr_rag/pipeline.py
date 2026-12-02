"""The full question-answering pipeline: retrieve -> rerank -> generate -> verify."""
from __future__ import annotations

import time
from pathlib import Path

from . import config
from . import generate as gen
from .generate import generate
from .ingest import load_pdf, load_url
from .search import HybridIndex
from .verify import verify


class HandbookAssistant:
    def __init__(self, source: str | Path, follow_links: bool = True):
        """source: a PDF file path, or a web page URL (http/https). For a URL, the pages and
        PDFs it links to on the same site are read too, unless follow_links is False."""
        source = str(source)
        if source.startswith(("http://", "https://")):
            self.chunks, data = load_url(source, config.CHUNK_WORDS, follow_links)
        else:
            data = Path(source).read_bytes()
            self.chunks = load_pdf(source, config.CHUNK_WORDS)
        self.source = source
        self.index = HybridIndex(self.chunks, data)

    def ask(self, question: str, mode: str = "hybrid+rerank", check: bool = True,
            model: str | None = None) -> dict:
        timings = {}
        t = time.perf_counter()
        ids = self.index.retrieve(question, mode)
        # show the model the passages in handbook order, so related sections read in sequence
        passages = [self.chunks[i] for i in sorted(ids)]
        timings["retrieve_s"] = round(time.perf_counter() - t, 2)

        t = time.perf_counter()
        ans = generate(question, passages, model)
        timings["generate_s"] = round(time.perf_counter() - t, 2)

        check_result = None
        if check and ans.found:
            t = time.perf_counter()
            check_result = verify(ans.answer, passages, ans.citations)
            timings["verify_s"] = round(time.perf_counter() - t, 2)

        return {
            "question": question,
            "found": ans.found,
            "answer": ans.answer,
            "cited": bool(ans.citations),
            "raw": gen.last_raw,
            "sources": [{"n": n, "section": passages[n - 1].section, "page": passages[n - 1].page,
                         "pages": passages[n - 1].pages, "source": passages[n - 1].source,
                         "text": passages[n - 1].text}
                        for n in ans.citations],
            "retrieved": [{"section": c.section, "page": c.page, "pages": c.pages} for c in passages],
            "verification": check_result,
            "timings": timings,
        }
