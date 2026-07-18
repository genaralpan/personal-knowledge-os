"""微信聊天记录加载器。

定义标准中间格式 ``ChatMessage``，适配 WeChatMsg / 留痕 等工具的 CSV 导出。
列名通过 ``column_map`` 重映射，默认匹配 ``samples/wechat_export.csv`` 的标准列。
WeChatMsg 真实导出列名差异较大，请按实际列名调整 ``column_map``。
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Mapping

from loguru import logger

from knowledge_base.models.conversation import ChatMessage, ChatType
from knowledge_base.utils import gen_id, sha256_text

# 标准列名（也是 samples/wechat_export.csv 的列名）
STANDARD_COLUMN_MAP: dict[str, str] = {
    "msg_id": "msg_id",
    "chat_id": "chat_id",
    "chat_type": "chat_type",
    "chat_name": "chat_name",
    "sender_id": "sender_id",
    "sender_name": "sender_name",
    "content": "content",
    "timestamp": "timestamp",
}

# WeChatMsg 导出常见列名（不同版本可能不同，按需调整）
WECHATMSG_COLUMN_MAP: dict[str, str] = {
    "msg_id": "msg_id",
    "chat_id": "talker",          # 群为 xxx@chatroom，个人为 wxid
    "chat_type": "_chat_type",    # 无此列时由 chat_id 推断
    "chat_name": "room_name",     # 群名/备注名
    "sender_id": "is_send",       # WeChatMsg 常以 is_send(0/1) 表示
    "sender_name": "sender",
    "content": "msg",
    "timestamp": "time",          # 常为 "yyyy/mm/dd hh:mm:ss" 或 yyyy-mm-dd hh:mm:ss
}


def _parse_timestamp(raw: str) -> datetime:
    raw = (raw or "").strip()
    # 兼容常见格式
    for fmt in (
        "%Y-%m-%d %H:%M:%S",
        "%Y/%m/%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y/%m/%d %H:%M",
    ):
        try:
            return datetime.strptime(raw, fmt)
        except ValueError:
            continue
    # 兜底：截到秒
    return datetime.fromisoformat(raw.replace("T", " ")[:19])


def _infer_chat_type(chat_id: str, chat_name: str, explicit: str | None) -> ChatType:
    if explicit:
        e = explicit.strip().lower()
        if "group" in e or "群" in explicit:
            return ChatType.GROUP
        if "file" in e or "助手" in chat_name or "传输" in chat_name:
            return ChatType.FILEHELPER
        if "personal" in e or "单" in explicit:
            return ChatType.PERSONAL
    if chat_name and ("文件传输助手" in chat_name):
        return ChatType.FILEHELPER
    if chat_id and chat_id.endswith("@chatroom"):
        return ChatType.GROUP
    return ChatType.PERSONAL


def load_wechat_csv(
    path: str | Path,
    column_map: Mapping[str, str] | None = None,
    encoding: str = "utf-8",
) -> list[ChatMessage]:
    """从 CSV 加载为 ChatMessage 列表。

    Args:
        path: CSV 文件路径。
        column_map: 标准字段 -> CSV 实际列名。默认 STANDARD_COLUMN_MAP。
        encoding: 文件编码（WeChatMsg 导出常为 utf-8 或 utf-8-sig）。
    """
    import pandas as pd

    cmap = dict(column_map or STANDARD_COLUMN_MAP)
    df = pd.read_csv(path, dtype=str, encoding=encoding).fillna("")

    def col(field: str) -> str:
        return df[cmap[field]] if cmap.get(field) and cmap[field] in df.columns else ""

    messages: list[ChatMessage] = []
    for i in range(len(df)):
        msg_id = str(col("msg_id").iloc[i]) if cmap.get("msg_id") and cmap["msg_id"] in df.columns else ""
        if not msg_id:
            msg_id = f"row-{i}"
        chat_id = str(col("chat_id").iloc[i]) if cmap.get("chat_id") and cmap["chat_id"] in df.columns else msg_id
        chat_name = str(col("chat_name").iloc[i]) if cmap.get("chat_name") and cmap["chat_name"] in df.columns else chat_id
        ct_raw = str(col("chat_type").iloc[i]) if cmap.get("chat_type") and cmap["chat_type"] in df.columns else None
        content = str(col("content").iloc[i])
        ts_raw = str(col("timestamp").iloc[i])
        if not content.strip() or not ts_raw.strip():
            continue
        sender_id = str(col("sender_id").iloc[i]) if cmap.get("sender_id") and cmap["sender_id"] in df.columns else ""
        sender_name = str(col("sender_name").iloc[i]) if cmap.get("sender_name") and cmap["sender_name"] in df.columns else ""
        if not sender_name:
            sender_name = sender_id or "未知"
        ts = _parse_timestamp(ts_raw)
        chat_type = _infer_chat_type(chat_id, chat_name, ct_raw)
        content_blob = f"{msg_id}|{ts.isoformat()}|{content}"
        messages.append(
            ChatMessage(
                id=msg_id,
                msg_id=msg_id,
                chat_id=chat_id,
                chat_type=chat_type,
                chat_name=chat_name,
                sender_id=sender_id,
                sender_name=sender_name,
                content=content,
                timestamp=ts,
                checksum=sha256_text(content_blob),
            )
        )
    logger.info("从 CSV 加载微信消息: {} 条 <- {}", len(messages), path)
    return messages


def load_wechat_html(path: str | Path, encoding: str = "utf-8") -> list[ChatMessage]:
    """从 WeChatMsg HTML 导出加载（尽力而为，列结构差异大时建议改用 CSV）。

    优先尝试解析其中的表格；失败则抛出并提示导出为 CSV。
    """
    import pandas as pd

    try:
        tables = pd.read_html(path, encoding=encoding)
    except Exception as e:  # noqa: BLE001
        raise NotImplementedError(
            "HTML 解析失败，建议在 WeChatMsg 中改用「导出为 CSV」后使用 load_wechat_csv。"
        ) from e
    if not tables:
        raise NotImplementedError("HTML 中未发现可解析的消息表格，请改用 CSV 导出。")
    # 合并所有表，复用 CSV 列映射逻辑
    df = pd.concat(tables, ignore_index=True)
    tmp = Path(path).with_suffix(".merged.csv")
    df.to_csv(tmp, index=False, encoding="utf-8")
    logger.info("HTML 解析为临时 CSV: {}", tmp)
    return load_wechat_csv(tmp, column_map=WECHATMSG_COLUMN_MAP, encoding="utf-8")
