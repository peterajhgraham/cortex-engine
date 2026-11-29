"""Paged cache of spike-token embeddings for streaming inference.

Consecutive streaming windows overlap heavily (600 ms windows every 50 ms
share 550 ms), so the tokens of the overlapping events need not be recomputed.
Pages are fixed-size slices of one preallocated (num_pages, page_size, D)
tensor, keyed by (session_id, bin_start), with least-recently-used eviction:
the vLLM paged-attention layout, applied to embeddings.

Not yet wired into the request path (see ROADMAP.md). Not thread-safe: use it
from the single inference thread.
"""

from __future__ import annotations

from collections import OrderedDict

import torch
from torch import Tensor

from cortex.serve.metrics import KV_CACHE_HIT_RATE, KV_CACHE_PAGES_USED

Key = tuple[str, int]  # (session_id, bin_start)


class StreamingEmbeddingCache:
    """Fixed pool of pages, each holding up to page_size (hidden_dim,) embeddings."""

    def __init__(
        self,
        num_pages: int = 128,
        page_size: int = 64,
        hidden_dim: int = 512,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> None:
        self.page_size = page_size
        self._pool = torch.zeros(num_pages, page_size, hidden_dim, dtype=dtype, device=device)
        self._pages: OrderedDict[Key, tuple[int, int]] = (
            OrderedDict()
        )  # key -> (page, n); LRU first
        self._free = list(range(num_pages))
        self._hits = self._misses = 0

    @property
    def pages_used(self) -> int:
        return len(self._pages)

    @property
    def hit_rate(self) -> float:
        total = self._hits + self._misses
        return self._hits / total if total else 0.0

    def read(self, session_id: str, bin_start: int) -> Tensor | None:
        """(n, hidden_dim) cached embeddings, or None on a miss."""
        entry = self._pages.get((session_id, bin_start))
        if entry is None:
            self._misses += 1
        else:
            self._hits += 1
            self._pages.move_to_end((session_id, bin_start))
        KV_CACHE_HIT_RATE.set(self.hit_rate)
        return None if entry is None else self._pool[entry[0], : entry[1]]

    def write(self, session_id: str, bin_start: int, embeddings: Tensor) -> None:
        """Store up to page_size rows of (E, hidden_dim) embeddings, evicting the LRU page if full."""
        key = (session_id, bin_start)
        if key in self._pages:
            page = self._pages.pop(key)[0]
        elif self._free:
            page = self._free.pop()
        else:
            page = self._pages.popitem(last=False)[1][0]
        n = min(len(embeddings), self.page_size)
        self._pool[page, :n] = embeddings[:n].detach().to(self._pool)
        self._pages[key] = (page, n)
        KV_CACHE_PAGES_USED.set(self.pages_used)

    def evict_session(self, session_id: str) -> int:
        """Free every page of session_id; returns how many."""
        keys = [k for k in self._pages if k[0] == session_id]
        for k in keys:
            self._free.append(self._pages.pop(k)[0])
        KV_CACHE_PAGES_USED.set(self.pages_used)
        return len(keys)
