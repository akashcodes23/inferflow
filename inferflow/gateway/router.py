"""Consistent-hash ring with virtual nodes.

The same routing key keeps landing on the same worker (good for cache/session
locality), and adding or removing a worker only remaps ~1/N of the keys.
"""
from __future__ import annotations

import bisect
import hashlib
import random


def _hash(value: str) -> int:
    return int.from_bytes(hashlib.md5(value.encode()).digest()[:8], "big")


class HashRing:
    def __init__(self, nodes: dict[str, str] | None = None, virtual_nodes: int = 100) -> None:
        self.virtual_nodes = virtual_nodes
        self._points: list[int] = []
        self._owners: dict[int, str] = {}
        self._urls: dict[str, str] = {}
        self.update(nodes or {})

    def update(self, nodes: dict[str, str]) -> None:
        """Rebuild the ring only if membership changed."""
        if nodes == self._urls:
            return
        self._urls = dict(nodes)
        points: dict[int, str] = {}
        for node_id in nodes:
            for i in range(self.virtual_nodes):
                points[_hash(f"{node_id}#{i}")] = node_id
        self._owners = points
        self._points = sorted(points)

    def __len__(self) -> int:
        return len(self._urls)

    def candidates(self, key: str, count: int = 2) -> list[tuple[str, str]]:
        """Up to `count` distinct (worker_id, url) pairs, primary first, for failover."""
        if not self._points:
            return []
        start = bisect.bisect(self._points, _hash(key)) % len(self._points)
        picked: list[str] = []
        for offset in range(len(self._points)):
            owner = self._owners[self._points[(start + offset) % len(self._points)]]
            if owner not in picked:
                picked.append(owner)
                if len(picked) == min(count, len(self._urls)):
                    break
        return [(w, self._urls[w]) for w in picked]

    def p2c_candidates(self, in_flight: dict[str, int]) -> list[tuple[str, str]]:
        """Power-of-two-choices: pick two random workers, prefer fewer in-flight, failover to the other."""
        if not self._urls:
            return []
        if len(self._urls) == 1:
            return list(self._urls.items())
        a, b = random.sample(list(self._urls.items()), 2)
        if in_flight.get(b[0], 0) < in_flight.get(a[0], 0):
            return [b, a]
        return [a, b]
