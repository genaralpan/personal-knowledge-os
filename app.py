"""FastAPI 入口。

启动：
  python -m knowledge_base.cli serve
  # 或 uvicorn app:app --port 8000
打开浏览器访问 http://localhost:8000/ 即可使用对话界面。
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from knowledge_base.ingest import ingest_wechat_messages
from knowledge_base.ingestion.wechat_loader import load_wechat_csv
from knowledge_base.llm.memory import ConversationMemory
from knowledge_base.pipeline import answer
from knowledge_base.runtime import get_container
from knowledge_base.scheduler.incremental_indexer import index_document_file

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
UPLOAD_DIR = BASE_DIR / "data" / "uploads"

_sessions: dict[str, ConversationMemory] = {}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # 预热容器（加载 embedding/reranker 模型、连接存储）
    get_container()
    yield


app = FastAPI(title="企业级知识中台", version="0.1.0", lifespan=lifespan)

if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ---------------- models ----------------
class ChatRequest(BaseModel):
    question: str
    session_id: str = "default"
    intent: Literal["chat", "document", "both"] | None = None


class ChatResponse(BaseModel):
    answer: str
    rewritten_query: str
    citations: list[str]
    intent: str


# ---------------- helpers ----------------
async def _save_upload(file: UploadFile) -> Path:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    data = await file.read()
    safe = Path(file.filename or "upload.bin").name
    dest = UPLOAD_DIR / safe
    dest.write_bytes(data)
    return dest


# ---------------- routes ----------------
@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/stats")
def stats() -> dict:
    c = get_container()
    return {
        "chat": {"vector": c.vector_store.count("chat"), "bm25": c.bm25_store.count("chat")},
        "document": {
            "vector": c.vector_store.count("document"),
            "bm25": c.bm25_store.count("document"),
        },
    }


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    c = get_container()
    mem = _sessions.setdefault(req.session_id, ConversationMemory())
    res = answer(c, req.question, mem, req.intent)
    return ChatResponse(
        answer=res.answer,
        rewritten_query=res.rewritten_query,
        citations=res.citations,
        intent=res.intent,
    )


@app.post("/ingest/wechat")
async def ingest_wechat(file: UploadFile) -> dict:
    """上传微信聊天 CSV 导入。"""
    c = get_container()
    dest = await _save_upload(file)
    messages = load_wechat_csv(str(dest))
    n = ingest_wechat_messages(c, messages)
    return {"indexed_chunks": n, "file": dest.name}


@app.post("/ingest/document")
async def ingest_document(file: UploadFile) -> JSONResponse:
    """上传 PDF/Word/Excel 文档导入。"""
    c = get_container()
    dest = await _save_upload(file)
    try:
        n = index_document_file(c, str(dest))
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"error": f"解析失败: {e}"}, status_code=500)
    return JSONResponse({"indexed_chunks": n, "file": dest.name})


@app.get("/")
def index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))
