"""核心数据模型。统一用 Chunk 承载不同来源（文档/聊天），靠 parent_type 区分。"""
from knowledge_base.models.chunk import Chunk, ChunkType, Hit, estimate_tokens
from knowledge_base.models.conversation import ChatMessage, ChatType, Conversation
from knowledge_base.models.document import Document, DocumentStatus

__all__ = [
    "Chunk",
    "ChunkType",
    "Hit",
    "estimate_tokens",
    "ChatMessage",
    "ChatType",
    "Conversation",
    "Document",
    "DocumentStatus",
]
