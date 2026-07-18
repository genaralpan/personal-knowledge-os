"""会话语义重构（差异化核心）。

聊天记录**不逐条切块**，而是：
  1. 按 chat_id 分组、按时间排序；
  2. 时间间隔超过 gap_minutes 则开启新会话；
  3. 会话内累积，超过 max_tokens 时落一个 chunk（会话不结束，可拆多 chunk）；
  4. 拼成带"谁说了什么 + 时间"的结构化文本。

输出 ConversationChunk（一个会话 + 一个 chunk），供索引流程落库与向量化。
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Iterable

from loguru import logger

from knowledge_base.models.chunk import Chunk, ChunkType, estimate_tokens
from knowledge_base.models.conversation import ChatMessage, ChatType, Conversation
from knowledge_base.utils import gen_id, sha256_text

_CHAT_TYPE_LABEL = {
    ChatType.GROUP: "群聊",
    ChatType.PERSONAL: "个人",
    ChatType.FILEHELPER: "文件传输助手",
}


def _gap_minutes(a: datetime, b: datetime) -> float:
    return abs((b - a).total_seconds()) / 60.0


def _format_header(chat_name: str, chat_type: ChatType, start: datetime, end: datetime, senders: list[str]) -> str:
    label = _CHAT_TYPE_LABEL.get(chat_type, "会话")
    window = start.strftime("%Y-%m-%d %H:%M")
    if start.date() == end.date() and start != end:
        window += f"~{end.strftime('%H:%M')}"
    elif start != end:
        window += f"~{end.strftime('%Y-%m-%d %H:%M')}"
    people = "、".join(senders) if senders else ""
    head = f"【{label}: {chat_name}】 {window}"
    if people:
        head += f"  参与人: {people}"
    return head


def _format_block(chat_name: str, chat_type: ChatType, msgs: list[ChatMessage]) -> str:
    senders = list(dict.fromkeys(m.sender_name for m in msgs if m.sender_name))
    header = _format_header(chat_name, chat_type, msgs[0].timestamp, msgs[-1].timestamp, senders)
    lines = [header]
    for m in msgs:
        ts = m.timestamp.strftime("%H:%M")
        lines.append(f"[{ts}] {m.sender_name}: {m.content}")
    return "\n".join(lines)


@dataclass
class ConversationChunk:
    conversation: Conversation
    chunk: Chunk


def _group_by_chat(messages: Iterable[ChatMessage]) -> dict[str, list[ChatMessage]]:
    groups: dict[str, list[ChatMessage]] = {}
    for m in messages:
        groups.setdefault(m.chat_id, []).append(m)
    for cid in groups:
        groups[cid].sort(key=lambda x: x.timestamp)
    return groups


def _build_conversation(msgs: list[ChatMessage]) -> Conversation:
    """按整个会话（首末消息）构造 Conversation，作为同会话所有 chunk 的共享锚点。"""
    first = msgs[0]
    last = msgs[-1]
    senders = list(dict.fromkeys(m.sender_name for m in msgs if m.sender_name))
    conv_id = "conv:" + sha256_text(f"{first.chat_id}|{first.timestamp.isoformat()}")[:16]
    return Conversation(
        id=conv_id,
        chat_id=first.chat_id,
        chat_type=first.chat_type,
        chat_name=first.chat_name,
        start_ts=first.timestamp,
        end_ts=last.timestamp,
        message_ids=[m.id for m in msgs],
        participant_count=len(senders),
    )


def _build_chunk(msgs: list[ChatMessage], conv: Conversation) -> Chunk:
    """构造一个 chunk（引用共享的 conv.id），时间窗/发言人取自本 chunk 的子范围。"""
    first = msgs[0]
    last = msgs[-1]
    senders = list(dict.fromkeys(m.sender_name for m in msgs if m.sender_name))
    content = _format_block(first.chat_name, first.chat_type, msgs)
    return Chunk(
        id=gen_id(),
        parent_type=ChunkType.CONVERSATION,
        parent_id=conv.id,
        content=content,
        checksum=sha256_text(content),
        meta={
            "chat_id": conv.chat_id,
            "chat_type": conv.chat_type.value,
            "chat_name": conv.chat_name,
            "start_ts": first.timestamp,  # 存 datetime，落 chroma 前会被 sanitize
            "end_ts": last.timestamp,
            "sender_names": senders,
            "msg_ids": [m.msg_id for m in msgs],
            "conversation_id": conv.id,
        },
    )


def build_conversation_chunks(
    messages: Iterable[ChatMessage],
    gap_minutes: int = 30,
    max_tokens: int = 800,
) -> list[ConversationChunk]:
    """将消息流重构为 ConversationChunk 列表。"""
    groups = _group_by_chat(messages)
    results: list[ConversationChunk] = []
    total_sessions = 0
    for msgs in groups.values():
        session: list[ChatMessage] = []
        prev_ts: datetime | None = None
        for m in msgs:
            new_session = prev_ts is None or _gap_minutes(prev_ts, m.timestamp) > gap_minutes
            if new_session and session:
                results.extend(_split_session(session, max_tokens))
                total_sessions += 1
                session = []
            session.append(m)
            prev_ts = m.timestamp
        if session:
            results.extend(_split_session(session, max_tokens))
            total_sessions += 1
    logger.info(
        "会话重构完成: {} 条消息 -> {} 个会话 -> {} 个 chunk",
        sum(len(v) for v in groups.values()),
        total_sessions,
        len(results),
    )
    return results


def _split_session(msgs: list[ChatMessage], max_tokens: int) -> list[ConversationChunk]:
    """一个会话可能拆成多个 chunk，但共享同一 Conversation。"""
    conv = _build_conversation(msgs)
    out: list[ConversationChunk] = []
    cur: list[ChatMessage] = []
    for m in msgs:
        cur.append(m)
        if len(cur) > 1 and estimate_tokens(_format_block(cur[0].chat_name, cur[0].chat_type, cur)) >= max_tokens:
            out.append(ConversationChunk(conversation=conv, chunk=_build_chunk(cur, conv)))
            cur = []
    if cur:
        out.append(ConversationChunk(conversation=conv, chunk=_build_chunk(cur, conv)))
    return out
