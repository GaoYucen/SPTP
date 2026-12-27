"""Exact shortest walks through ordered vertex groups on nonnegative digraphs.

Vertices are numbered 0..n-1. Use Graph(n, edges).solve(source, target,
groups, method="global"). Results contain both cost and a witness walk.
"""
from __future__ import annotations

from dataclasses import dataclass
from heapq import heapify, heappop, heappush
from math import inf, isfinite


@dataclass(frozen=True)
class Result:
    cost: int | float
    path: tuple[int, ...]
    settled: int


class Graph:
    """Read-only after construction. Keep only the cheapest parallel arc."""

    def __init__(self, n, edges):
        if type(n) is not int or n <= 0:
            raise ValueError("n must be a positive integer")
        self.n = n
        self._adj = [{} for _ in range(n)]
        for u, v, w in edges:
            self._check(u)
            self._check(v)
            if type(w) not in (int, float) or w < 0 or (type(w) is float and not isfinite(w)):
                raise ValueError("weights must be finite and nonnegative")
            row = self._adj[u]
            if w < row.get(v, inf):
                row[v] = w

    def _check(self, v):
        if type(v) is not int or not 0 <= v < self.n:
            raise ValueError(f"invalid vertex {v!r}")

    def solve(self, source, target, groups, method="global"):
        """A visit can meet consecutive overlapping groups. A walk may revisit vertices."""
        self._check(source)
        self._check(target)
        goals = []
        for group in groups:
            vertices = set()
            for v in group:
                self._check(v)
                vertices.add(v)
            if not vertices:
                raise ValueError("empty required group")
            goals.append(vertices)
        goals.append({target})
        if method == "stage":
            return self._stage(source, goals)
        if method == "global":
            return self._global(source, goals)
        if method == "layered":
            return self._layered(source, goals, False)
        if method == "multiheap":
            return self._layered(source, goals, True)
        raise ValueError(f"unknown method: {method}")

    def _stage(self, source, goals):
        """Repeated multi-source Dijkstra with exact prefix costs as offsets."""
        seeds = {source: 0}
        parents = []
        settled = 0
        for goal in goals:
            pred = {}
            parents.append(pred)
            best = seeds.copy()
            queue = [(d, v) for v, d in seeds.items()]
            heapify(queue)
            seeds = {}
            while queue:
                d, u = heappop(queue)
                if d != best[u]:
                    continue
                settled += 1
                if u in goal:
                    seeds[u] = d
                    if len(seeds) == len(goal):
                        break
                for v, w in self._adj[u].items():
                    alt = d + w
                    if alt < best.get(v, inf):
                        best[v] = alt
                        pred[v] = u
                        heappush(queue, (alt, v))
                # Lazy deletion, compact stale entries to bound heap storage.
                if len(queue) > 2 * self.n:
                    queue = [(a, v) for a, v in queue if a == best[v]]
                    heapify(queue)
            if not seeds:
                return Result(inf, (), settled)
        v, cost = next(iter(seeds.items()))
        path = [v]
        for pred in reversed(parents):
            while v in pred:
                v = pred[v]
                path.append(v)
        return Result(cost, tuple(reversed(path)), settled)

    def _global(self, source, goals):
        """Interleave searches. Once all goals of layer i settle, close layers <= i."""
        n = self.n
        limit = 2 * n * len(goals)
        first = 0
        left = list(map(len, goals))
        best = {source: 0}
        pred = {}
        queue = [(0, source)]
        settled = 0
        while queue:
            d, state = heappop(queue)
            i, u = divmod(state, n)
            if i < first or d != best[state]:
                continue
            settled += 1
            if u in goals[i]:
                if i + 1 == len(goals):
                    return _result(d, state, pred, n, settled)
                # A zero-cost transition at the same vertex starts the next layer.
                nxt = state + n
                if d < best.get(nxt, inf):
                    best[nxt] = d
                    pred[nxt] = state
                    heappush(queue, (d, nxt))
                left[i] -= 1
                if left[i] == 0:
                    first = i + 1
                    continue
            base = i * n
            for v, w in self._adj[u].items():
                nxt = base + v
                alt = d + w
                if alt < best.get(nxt, inf):
                    best[nxt] = alt
                    pred[nxt] = state
                    heappush(queue, (alt, nxt))
            if len(queue) > limit:
                queue = [(a, v) for a, v in queue if v >= first * n and a == best[v]]
                heapify(queue)
        return Result(inf, (), settled)

    def _layered(self, source, goals, multi):
        """Implicit first-hit reduction. Optional linear scan across per-stage heaps."""
        n = self.n
        k = len(goals)
        def advance(i, v):
            while i < k and v in goals[i]:
                i += 1
            return i

        start = advance(0, source)
        state = start * n + source
        queues = [[] for _ in range(k + 1 if multi else 1)]
        queues[start if multi else 0].append((0, state))
        pred = {}
        best = {state: 0}
        settled = 0
        while True:
            if multi:
                # Inspect all heads. Pop ONLY the winning heap.
                q = min((h for h in queues if h), key=lambda h: h[0], default=None)
            else:
                q = queues[0]
            if not q:
                return Result(inf, (), settled)
            d, state = heappop(q)
            if best[state] != d:
                continue
            i, u = divmod(state, n)
            settled += 1
            if i == k:
                return _result(d, state, pred, n, settled)
            for v, w in self._adj[u].items():
                j = advance(i, v)
                nxt = j * n + v
                alt = d + w
                if alt < best.get(nxt, inf):
                    best[nxt] = alt
                    pred[nxt] = state
                    heappush(queues[j if multi else 0], (alt, nxt))


def _result(cost, state, pred, n, settled):
    path = [state % n]
    while state in pred:
        state = pred[state]
        if state % n != path[-1]:
            path.append(state % n)
    return Result(cost, tuple(reversed(path)), settled)


if __name__ == "__main__":
    import argparse
    import json
    from dataclasses import asdict
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instance", type=argparse.FileType("r"))
    parser.add_argument("--method", choices=["stage", "global", "layered", "multiheap"],
                        default="global")
    args = parser.parse_args()
    data = json.load(args.instance)
    answer = Graph(data["n"], data["edges"]).solve(data["source"], data["target"],
                                                   data["groups"], args.method)
    result = asdict(answer)
    if result["cost"] == inf:
        result["cost"] = None
    print(json.dumps(result, allow_nan=False))
