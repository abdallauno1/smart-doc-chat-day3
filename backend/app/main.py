
"""
FastAPI backend for Day 3 of "Smart Document Chat (RAG)".
Same features as Day 2 (persistent Chroma, /upload, /ask, /stats).
"""
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Literal
from .rag import RagEngine

app = FastAPI(title="Smart Document Chat — Day 3", version="0.3.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class AskRequest(BaseModel):
    question: str = Field(...)
    namespace: str = Field(default="default")
    top_k: int = Field(default=4, ge=1, le=20)
    provider: Literal["openai", "local"] = Field(default="openai")

class AskResponse(BaseModel):
    answer: str
    sources: List[str] = Field(default_factory=list)

class StatsResponse(BaseModel):
    namespace: str
    chunks: int

engine = RagEngine()

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/upload")
async def upload(
    file: UploadFile = File(...),
    namespace: str = Form("default"),
    provider: Literal["openai", "local"] = Form("openai"),
):
    try:
        content = await file.read()
        added = engine.ingest_file(namespace=namespace, file_bytes=content, filename=file.filename, provider=provider)
        return {"namespace": namespace, "chunks_added": added}
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal error: {e}")

@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest):
    if not payload.question.strip():
        raise HTTPException(status_code=400, detail="Question must not be empty.")
    try:
        answer, sources = engine.answer(
            question=payload.question,
            namespace=payload.namespace,
            top_k=payload.top_k,
            provider=payload.provider,
        )
        return AskResponse(answer=answer, sources=sources)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal error: {e}")

@app.get("/stats", response_model=StatsResponse)
def stats(namespace: str = "default", provider: Literal["openai", "local"] = "openai"):
    try:
        n = engine.count(namespace=namespace, provider=provider)
        return StatsResponse(namespace=namespace, chunks=n)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal error: {e}")
