"""运行时容器：集中装配并缓存所有组件（embedder/reranker/llm 等重对象只初始化一次）。"""
from __future__ import annotations

from functools import lru_cache

from loguru import logger

from knowledge_base.config import Settings, get_settings
from knowledge_base.embedding.bm25_store import BM25LocalStore
from knowledge_base.embedding.embedder import Embedder, build_embedder
from knowledge_base.embedding.reranker import Reranker, build_reranker
from knowledge_base.embedding.vector_store import ChromaVectorStore, VectorStore
from knowledge_base.llm.answer_generator import AnswerGenerator
from knowledge_base.llm.base import LLMProvider, build_llm
from knowledge_base.llm.citation_formatter import CitationFormatter
from knowledge_base.llm.query_rewriter import QueryRewriter
from knowledge_base.retriever.chat_retriever import ChatRetriever
from knowledge_base.retriever.context_builder import ContextBuilder
from knowledge_base.retriever.document_retriever import DocumentRetriever
from knowledge_base.retriever.hybrid_retriever import HybridRetriever
from knowledge_base.storage.local_object_store import LocalObjectStore
from knowledge_base.storage.sqlite_repo import SQLiteMetadataRepo


class Container:
    """一次性装配所有依赖，供 CLI / API 共用。"""

    def __init__(self, cfg: Settings):
        self.cfg = cfg
        # 存储
        self.repo = SQLiteMetadataRepo(cfg.storage.sqlite_path)
        self.object_store = LocalObjectStore(cfg.storage.object_store_path)
        # 索引与模型
        self.embedder: Embedder = build_embedder(cfg)
        self.vector_store: VectorStore = ChromaVectorStore(cfg.storage.chroma_path)
        self.bm25_store = BM25LocalStore(self.repo)
        self.reranker: Reranker = build_reranker(cfg)
        # LLM
        self.llm: LLMProvider = build_llm(cfg)
        # 检索
        self.hybrid = HybridRetriever(
            self.embedder, self.vector_store, self.bm25_store, cfg.retrieval
        )
        self.chat_retriever = ChatRetriever(self.hybrid)
        self.document_retriever = DocumentRetriever(self.hybrid)
        self.context_builder = ContextBuilder(max_tokens=3000)
        # LLM 编排
        self.rewriter = QueryRewriter(self.llm)
        self.generator = AnswerGenerator(self.llm)
        self.citation = CitationFormatter()
        logger.info("运行时容器装配完成")


@lru_cache
def get_container() -> Container:
    return Container(get_settings())
