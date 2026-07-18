"""数据采集 loaders。"""
from knowledge_base.ingestion.wechat_loader import (
    STANDARD_COLUMN_MAP,
    load_wechat_csv,
    load_wechat_html,
)

__all__ = ["STANDARD_COLUMN_MAP", "load_wechat_csv", "load_wechat_html"]
