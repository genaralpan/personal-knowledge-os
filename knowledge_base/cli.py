"""命令行入口。

用法：
  python -m knowledge_base.cli ingest-wechat --path samples/wechat_export.csv
  python -m knowledge_base.cli chat
  python -m knowledge_base.cli stats
  python -m knowledge_base.cli serve
"""
from __future__ import annotations

import argparse
import sys


def cmd_ingest_wechat(args: argparse.Namespace) -> None:
    from knowledge_base.ingest import ingest_wechat_messages
    from knowledge_base.ingestion.wechat_loader import load_wechat_csv
    from knowledge_base.runtime import get_container

    container = get_container()
    messages = load_wechat_csv(args.path, encoding=args.encoding)
    n = ingest_wechat_messages(container, messages)
    print(f"导入完成：新增 {n} 个聊天 chunk（已写入向量库 + BM25 + SQLite）")


def cmd_ingest_doc(args: argparse.Namespace) -> None:
    from knowledge_base.scheduler.incremental_indexer import index_document_file
    from knowledge_base.runtime import get_container

    container = get_container()
    n = index_document_file(container, args.path)
    if n == 0:
        print(f"文档未变更，跳过：{args.path}")
    else:
        print(f"文档已索引：{args.path} -> {n} 个 chunk")


def cmd_stats(args: argparse.Namespace) -> None:
    from knowledge_base.runtime import get_container

    c = get_container()
    print(f"chat      向量={c.vector_store.count('chat'):>6}  bm25={c.bm25_store.count('chat'):>6}")
    print(f"document  向量={c.vector_store.count('document'):>6}  bm25={c.bm25_store.count('document'):>6}")


def cmd_chat(args: argparse.Namespace) -> None:
    from knowledge_base.llm.memory import ConversationMemory
    from knowledge_base.pipeline import answer
    from knowledge_base.runtime import get_container

    container = get_container()
    mem = ConversationMemory()
    print("=" * 60)
    print("企业知识中台 · 问答模式（输入 exit 退出）")
    print("=" * 60)
    while True:
        try:
            q = input("\n你: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q.lower() in {"exit", "quit", "q"}:
            break
        res = answer(container, q, mem)
        print(f"[改写] {res.rewritten_query}")
        print(f"[意图] {res.intent}")
        print(f"\n助手: {res.answer}")
        if res.citations:
            print("\n来源:")
            for line in res.citations:
                print(f"  {line}")


def cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn

    uvicorn.run("app:app", host=args.host, port=args.port, reload=False)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="knowledge_base", description="企业级知识中台 CLI")
    sub = p.add_subparsers(dest="command", required=True)

    pw = sub.add_parser("ingest-wechat", help="导入微信聊天记录 CSV")
    pw.add_argument("--path", required=True)
    pw.add_argument("--encoding", default="utf-8")
    pw.set_defaults(func=cmd_ingest_wechat)

    pd_ = sub.add_parser("ingest-doc", help="导入文档 PDF/Word/Excel")
    pd_.add_argument("--path", required=True)
    pd_.set_defaults(func=cmd_ingest_doc)

    pc = sub.add_parser("chat", help="交互问答")
    pc.set_defaults(func=cmd_chat)

    ps = sub.add_parser("stats", help="查看索引统计")
    ps.set_defaults(func=cmd_stats)

    pv = sub.add_parser("serve", help="启动 FastAPI 服务")
    pv.add_argument("--host", default="0.0.0.0")
    pv.add_argument("--port", type=int, default=8000)
    pv.set_defaults(func=cmd_serve)

    return p


def _ensure_utf8_console() -> None:
    """Windows 下把 stdin/stdout 切到 UTF-8，避免中文 I/O 出现孤立代理项导致 tokenizer 崩溃。"""
    import sys

    if sys.platform == "win32":
        for stream_name in ("stdin", "stdout", "stderr"):
            stream = getattr(sys, stream_name, None)
            if stream is None:
                continue
            try:
                stream.reconfigure(encoding="utf-8")
            except Exception:  # noqa: BLE001
                pass


def main(argv: list[str] | None = None) -> int:
    _ensure_utf8_console()
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
