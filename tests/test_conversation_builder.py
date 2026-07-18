"""会话语义重构单测。"""
from datetime import datetime, timedelta

from knowledge_base.models.conversation import ChatMessage, ChatType
from knowledge_base.preprocess.conversation_builder import build_conversation_chunks


def _msg(mid, chat_id, chat_name, sender, content, ts, chat_type=ChatType.GROUP):
    return ChatMessage(
        id=mid,
        msg_id=mid,
        chat_id=chat_id,
        chat_type=chat_type,
        chat_name=chat_name,
        sender_name=sender,
        content=content,
        timestamp=ts,
    )


def test_split_by_time_gap():
    base = datetime(2024, 3, 12, 14, 0, 0)
    msgs = [
        _msg("a", "g", "项目组", "张三", "第一条消息", base),
        _msg("b", "g", "项目组", "李四", "第二条消息", base + timedelta(minutes=10)),
        _msg("c", "g", "项目组", "张三", "第三条消息", base + timedelta(minutes=120)),
    ]
    res = build_conversation_chunks(msgs, gap_minutes=30, max_tokens=10000)
    assert len(res) == 2  # 10 分钟同一会话，120 分钟开新会话
    assert res[0].conversation.message_ids == ["a", "b"]
    assert res[1].conversation.message_ids == ["c"]
    # 同一会话的两个 chunk 共享 conversation_id
    assert res[0].chunk.parent_id.startswith("conv:")


def test_chunk_format_has_header_and_lines():
    base = datetime(2024, 3, 12, 14, 0, 0)
    msgs = [
        _msg("a", "g", "项目组", "张三", "开会吗", base),
        _msg("b", "g", "项目组", "李四", "十点开", base + timedelta(minutes=1)),
    ]
    res = build_conversation_chunks(msgs, gap_minutes=30, max_tokens=10000)
    assert len(res) == 1
    text = res[0].chunk.content
    assert "群聊" in text and "项目组" in text
    assert "[14:00] 张三: 开会吗" in text
    assert "参与人" in text


def test_separate_chats_do_not_merge():
    base = datetime(2024, 3, 12, 14, 0, 0)
    msgs = [
        _msg("a", "g1", "项目组", "张三", "群一消息", base, ChatType.GROUP),
        _msg("b", "g2", "老板", "我", "私聊消息", base, ChatType.PERSONAL),
    ]
    res = build_conversation_chunks(msgs, gap_minutes=30, max_tokens=10000)
    chats = {c.chunk.meta["chat_id"] for c in res}
    assert chats == {"g1", "g2"}
    types = {c.chunk.meta["chat_type"] for c in res}
    assert types == {"group", "personal"}


def test_long_session_splits_into_multiple_chunks():
    base = datetime(2024, 3, 12, 14, 0, 0)
    # 50 条连续消息，max_tokens 很小，应拆成多个 chunk
    msgs = [
        _msg(f"m{i}", "g", "项目组", "张三", f"这是第{i}条比较长的消息内容用于撑大token", base + timedelta(minutes=i))
        for i in range(50)
    ]
    res = build_conversation_chunks(msgs, gap_minutes=30, max_tokens=80)
    assert len(res) > 1
    # 同一会话共享 conversation_id
    conv_ids = {c.chunk.parent_id for c in res}
    assert len(conv_ids) == 1
