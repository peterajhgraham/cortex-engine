"""Paged streaming embedding cache: hits, overwrites, LRU eviction, session cleanup."""

from __future__ import annotations

import torch

from cortex.cache.streaming import StreamingEmbeddingCache as Cache


def _emb(n: int, fill: float, d: int = 4) -> torch.Tensor:
    return torch.full((n, d), fill)


def test_miss_then_hit_returns_written_rows() -> None:
    cache = Cache(num_pages=4, page_size=8, hidden_dim=4)
    assert cache.read("s", 0) is None
    cache.write("s", 0, _emb(3, 1.0))
    got = cache.read("s", 0)
    assert got is not None and got.shape == (3, 4) and torch.all(got == 1.0)
    assert cache.hit_rate == 0.5


def test_overwrite_reuses_page_and_replaces_rows() -> None:
    cache = Cache(num_pages=2, page_size=8, hidden_dim=4)
    cache.write("s", 0, _emb(5, 1.0))
    cache.write("s", 0, _emb(2, 2.0))
    got = cache.read("s", 0)
    assert got is not None and got.shape == (2, 4) and torch.all(got == 2.0)
    assert cache.pages_used == 1


def test_rows_beyond_page_size_are_truncated() -> None:
    cache = Cache(num_pages=1, page_size=4, hidden_dim=4)
    cache.write("s", 0, _emb(10, 3.0))
    got = cache.read("s", 0)
    assert got is not None and got.shape == (4, 4)


def test_full_pool_evicts_least_recently_used() -> None:
    cache = Cache(num_pages=2, page_size=4, hidden_dim=4)
    cache.write("s", 0, _emb(1, 0.0))
    cache.write("s", 1, _emb(1, 1.0))
    assert cache.read("s", 0) is not None  # touch page 0 -> page 1 is now LRU
    cache.write("s", 2, _emb(1, 2.0))
    assert cache.read("s", 1) is None
    assert cache.read("s", 0) is not None and cache.read("s", 2) is not None
    assert cache.pages_used == 2


def test_evict_session_frees_only_that_session() -> None:
    cache = Cache(num_pages=4, page_size=4, hidden_dim=4)
    for b in range(2):
        cache.write("a", b, _emb(1, 0.0))
    cache.write("b", 0, _emb(1, 1.0))
    assert cache.evict_session("a") == 2
    assert cache.read("a", 0) is None and cache.read("b", 0) is not None
    assert cache.pages_used == 1
    for b in range(3):  # freed pages are reusable without evicting "b"
        cache.write("c", b, _emb(1, 2.0))
    assert cache.read("b", 0) is not None
