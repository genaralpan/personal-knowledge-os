"""预处理：会话重构、文档切块、摘要、主题抽取。"""
from knowledge_base.preprocess.conversation_builder import (
    ConversationChunk,
    build_conversation_chunks,
)

__all__ = ["ConversationChunk", "build_conversation_chunks"]
