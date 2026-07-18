"""聊天消息与会话模型。"""
from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class ChatType(str, Enum):
    GROUP = "group"
    PERSONAL = "personal"
    FILEHELPER = "filehelper"


class ChatMessage(BaseModel):
    """单条微信消息（标准中间格式，由各 loader 产出）。"""

    id: str
    msg_id: str  # native wechat id，增量去重 key
    chat_id: str  # 群 wxid / 联系人 wxid / "filehelper"
    chat_type: ChatType
    chat_name: str  # 展示名（群名 / 联系人备注）
    sender_id: str = ""
    sender_name: str
    content: str
    timestamp: datetime
    checksum: str = ""


class Conversation(BaseModel):
    """会话语义重构后的聚合单元（由 conversation_builder 产出）。"""

    id: str
    chat_id: str
    chat_type: ChatType
    chat_name: str
    start_ts: datetime
    end_ts: datetime
    message_ids: list[str] = Field(default_factory=list)
    participant_count: int = 0
