"""REST API for the handbook assistant.

    uvicorn api:app --port 8000

Interactive docs: http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import hashlib
import os
import tempfile
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from hr_rag import config
from hr_rag.ingest import NoTextError
from hr_rag.pipeline import HandbookAssistant

DEFAULT_PDF = Path(os.getenv("HR_RAG_PDF", "YU_Employee_Handbook_AC_March_2022.pdf"))


# ---------- request and response shapes (validated automatically, shown in /docs) ----------
class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    model: str | None = Field(None, description="Ollama model; default is the configured one")
    check: bool = Field(True, description="check every sentence against its source")


class Source(BaseModel):
    n: int
    section: str
    page: int
    source: str = ""
    text: str


class Evidence(BaseModel):
    passage: int
    text: str


class SentenceCheck(BaseModel):
    sentence: str
    supported: bool
    entailment: float
    evidence: Evidence | None = None


class Verification(BaseModel):
    faithfulness: float
    sentences: list[SentenceCheck]


class AskResponse(BaseModel):
    question: str
    found: bool
    answer: str
    cited: bool
    sources: list[Source]
    verification: Verification | None
    timings: dict[str, float]


class HandbookInfo(BaseModel):
    name: str
    passages: int


class UrlRequest(BaseModel):
    url: str = Field(pattern=r"^https?://", description="a web page with the policies")


# ---------- state: one handbook loaded at a time ----------
state: dict = {"assistant": None, "name": None}
lock = threading.Lock()   # the models run on CPU; handle one request at a time


def load(source: Path | str, name: str) -> None:
    state["assistant"] = HandbookAssistant(source)
    state["name"] = name

@asynccontextmanager
async def lifespan(app: FastAPI):
    if DEFAULT_PDF.exists():
        load(DEFAULT_PDF, DEFAULT_PDF.name)
    yield


app = FastAPI(title="Employee Handbook Assistant", version="1.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    a = state["assistant"]
    return {"status": "ok", "handbook": state["name"], "passages": len(a.chunks) if a else 0,
            "llm_model": config.LLM_MODEL, "reranker": config.RERANK_MODEL}


@app.post("/handbook", response_model=HandbookInfo)
def upload_handbook(file: UploadFile = File(...)) -> HandbookInfo:
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Please upload a PDF file.")
    data = file.file.read()
    path = Path(tempfile.gettempdir()) / f"handbook_{hashlib.sha1(data).hexdigest()[:16]}.pdf"
    path.write_bytes(data)
    with lock:
        try:
            load(path, file.filename)
        except NoTextError as e:
            raise HTTPException(422, str(e))
    return HandbookInfo(name=file.filename, passages=len(state["assistant"].chunks))


@app.post("/handbook/url", response_model=HandbookInfo)
def load_web_page(req: UrlRequest) -> HandbookInfo:
    with lock:
        try:
            load(req.url, req.url)
        except NoTextError as e:
            raise HTTPException(422, str(e))
        except Exception as e:                     # unreachable site, 404, not HTML, ...
            raise HTTPException(400, f"Could not read that page: {e}")
    return HandbookInfo(name=req.url, passages=len(state["assistant"].chunks))


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> dict:
    assistant = state["assistant"]
    if assistant is None:
        raise HTTPException(503, "No handbook loaded. Upload one with POST /handbook.")
    with lock:
        return assistant.ask(req.question, check=req.check, model=req.model)