"""引用格式化：把命中来源渲染成脚注行，与 context 中的 [n] 编号一一对应。"""
from __future__ import annotations

from datetime import datetime
from typing import Any

from knowledge_base.models.chunk import Hit


def _fmt_ts(v: Any) -> str:
    if v is None or v == "":
        return ""
    if isinstance(v, (int, float)):
        if v > 1e8:  # epoch 秒
            try:
                return datetime.fromtimestamp(float(v)).strftime("%Y-%m-%d %H:%M")
            except (OSError, ValueError, OverflowError):
                return str(v)
        return str(v)
    if isinstance(v, datetime):
        return v.strftime("%Y-%m-%d %H:%M")
    return str(v)


def _split_senders(v: Any) -> str:
    if isinstance(v, str):
        return v.replace("||", "、")
    if isinstance(v, (list, tuple)):
        return "、".join(str(x) for x in v)
    return str(v) if v else ""


class CitationFormatter:
    def format(self, hits: list[Hit]) -> list[str]:
        lines: list[str] = []
        for i, h in enumerate(hits, 1):
            m = h.meta or {}
            chat_type = m.get("chat_type")
            if chat_type:  # 聊天来源
                name = m.get("chat_name", "")
                start = _fmt_ts(m.get("start_ts"))
                end = _fmt_ts(m.get("end_ts"))
                window = f"{start}~{end}" if start and end else (start or end)
                senders = _split_senders(m.get("sender_names"))
                label = {"group": "群聊", "personal": "个人", "filehelper": "文件传输助手"}.get(
                    chat_type, chat_type
                )
                line = f"[{i}] {label}: {name}"
                if window:
                    line += f"  时间: {window}"
                if senders:
                    line += f"  发言人: {senders}"
            else:  # 文档来源
                title = m.get("title", "")
                page = m.get("page")
                src = m.get("source_type", "")
                line = f"[{i}] 文档: {title}"
                if src:
                    line += f"  类型: {src}"
                if page not in (None, ""):
                    line += f"  第 {page} 页"
            lines.append(line)
        return lines
