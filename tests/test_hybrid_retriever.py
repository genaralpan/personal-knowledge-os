"""混合检索单测：RRF 融合 + 时间衰减 + where 构建（不依赖 chroma/torch）。"""
from datetime import datetime

from knowledge_base.models.chunk import Hit
from knowledge_base.retriever.hybrid_retriever import apply_time_decay, rrf_fusion
from knowledge_base.retriever.metadata_filter import ChatFilter, build_chat_where


def _hit(cid, rank, meta=None, score=0.5):
    return Hit(chunk_id=cid, content=f"doc-{cid}", score=score, meta=meta or {}, rank=rank)


def test_rrf_combines_ranks():
    # vector: a>b>c ; bm25: b>c>a
    vector = [_hit("a", 1), _hit("b", 2), _hit("c", 3)]
    bm25 = [_hit("b", 1), _hit("c", 2), _hit("a", 3)]
    fused = rrf_fusion([vector, bm25], k=60)
    ids = [h.chunk_id for h in fused]
    # b: 1/62 + 1/61 ; a: 1/61 + 1/63 ; c: 1/63 + 1/62  → b > a > c
    assert ids[0] == "b"
    assert ids[1] == "a"
    assert ids[2] == "c"


def test_rrf_single_doc_only_in_one_list():
    fused = rrf_fusion([[_hit("x", 1)]], k=60)
    assert len(fused) == 1
    assert abs(fused[0].score - 1 / 61) < 1e-9


def test_time_decay_reorders_old_below_recent():
    now = datetime(2024, 3, 20)
    recent_end = datetime(2024, 3, 19).timestamp()
    old_end = datetime(2024, 3, 1).timestamp()
    h_recent = _hit("r", 1, {"end_ts": recent_end}, score=0.5)
    h_old = _hit("o", 1, {"end_ts": old_end}, score=0.9)  # 原始分更高
    apply_time_decay([h_old, h_recent], lam=0.1, now=now)
    # 衰减后近期应反超
    assert h_recent.score > h_old.score


def test_time_decay_skips_missing_end_ts():
    now = datetime(2024, 3, 20)
    h = _hit("x", 1, {}, score=0.7)
    apply_time_decay([h], lam=0.1, now=now)
    assert h.score == 0.7  # 无 end_ts 不衰减


def test_build_chat_where():
    f = ChatFilter(chat_id="g1", chat_type="group", time_start=datetime(2024, 3, 1), time_end=datetime(2024, 3, 31))
    w = build_chat_where(f)
    assert w is not None
    assert {"chat_id": "g1"} in w["$and"]
    assert any("end_ts" in c for c in w["$and"])
    assert any("start_ts" in c for c in w["$and"])


def test_build_chat_where_single_cond():
    w = build_chat_where(ChatFilter(chat_id="g1"))
    assert w == {"chat_id": "g1"}


def test_build_chat_where_empty():
    assert build_chat_where(None) is None
    assert build_chat_where(ChatFilter()) is None
