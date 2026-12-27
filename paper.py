"""Cost-only kernels for benchmarking. The dense variants use NumPy arrays.

Call via distance(graph, source, target, groups, method). The archived labels
'parallel_stage_dijkstra' and 'stage_dijkstra' correspond to global and stage.
"""
import heapq
import math

import numpy as np


def distance(graph, source, target, groups, method="global"):
    graph._check(source)
    graph._check(target)
    layers = [[source]]
    for group in groups:
        seen = {}
        for v in group:
            graph._check(v)
            seen[v] = None
        if not seen:
            raise ValueError("empty required group")
        layers.append(list(seen))
    layers.append([target])
    if method == "explicit":
        return _explicit(graph._adj, layers)
    if method in ("dfts", "first_hit"):
        return _frontiers(graph._adj, layers, method == "dfts")
    labels = np.full((len(layers), graph.n), np.inf)
    labels[0, source] = 0
    if method == "dfts_dense":
        return _frontiers(graph._adj, layers, True, labels)
    if method == "stage":
        return _stage(graph._adj, layers, labels)
    if method == "global":
        return _global(graph._adj, layers, labels)
    raise ValueError("unknown cost method")


def _stage(adj, layers, labels):
    for i in range(1, len(layers)):
        row = labels[i - 1]
        queue = [(row[v], v) for v in layers[i - 1] if row[v] < math.inf]
        heapq.heapify(queue)
        done = set()
        pending = set(layers[i])
        while queue and pending:
            d, u = heapq.heappop(queue)
            if u in done:
                continue
            done.add(u)
            if u in pending:
                pending.remove(u)
                labels[i, u] = d
            for v, w in adj[u].items():
                if v not in done and d + w < row[v]:
                    row[v] = d + w
                    heapq.heappush(queue, (row[v], v))
    return float(labels[-1, layers[-1][0]])


def _global(adj, layers, labels):
    # A monotone floor replaces repeated scans that disable all earlier flags.
    floor = 1
    queue = [(0, 1, layers[0][0])]
    done = [set() for _ in layers]
    pending = [set(group) for group in layers]
    while queue:
        d, i, u = heapq.heappop(queue)
        if i < floor or u in done[i]:
            continue
        done[i].add(u)
        for v, w in adj[u].items():
            if v not in done[i]:
                heapq.heappush(queue, (d + w, i, v))
        if u in pending[i]:
            labels[i, u] = d
            if i == len(layers) - 1:
                return float(labels[i, u])
            heapq.heappush(queue, (d, i + 1, u))
            pending[i].remove(u)
            if not pending[i]:
                floor = i + 1
    return math.inf


def _frontiers(adj, layers, separate, labels=None):
    """DFTS-style crossing edges with finalized sets, or a single-heap control.

    Pop the cheapest candidate across live frontiers. A goal is immediately
    transferred to the next frontier, not expanded in the previous one.
    A zero-cost state transfer also allows a visit to satisfy repeated groups.
    """
    k = len(layers) - 1
    pending = list(map(set, layers))
    done = [set() for _ in layers]
    queues = [[] for _ in range(k + 1 if separate else 1)]
    queues[1 if separate else 0].append((0, 1, layers[0][0]))
    if labels is not None:
        labels[1, layers[0][0]] = 0
    floor = 1
    while True:
        if separate:
            q = None
            for j in range(floor, k + 1):
                h = queues[j]
                if h and (q is None or h[0] < q[0]):
                    q = h
        else:
            q = queues[0]
        if not q:
            return math.inf
        d, i, u = heapq.heappop(q)
        if i < floor or u in done[i]:
            continue
        done[i].add(u)
        if u in pending[i]:
            if i == k:
                return d
            pending[i].remove(u)
            if not pending[i]:
                floor = i + 1
            if labels is not None:
                if d >= labels[i + 1, u]:
                    continue
                labels[i + 1, u] = d
            heapq.heappush(queues[i + 1 if separate else 0], (d, i + 1, u))
        else:
            for v, w in adj[u].items():
                if v not in done[i]:
                    if labels is not None:
                        if d + w >= labels[i, v]:
                            continue
                        labels[i, v] = d + w
                    heapq.heappush(q, (d + w, i, v))


def _explicit(adj, layers):
    """Build each layer of the directed product graph before searching.

    Zero-cost transitions are available at each group member. An optional
    explicit baseline, with memory proportional to all replicated edges.
    """
    n = len(adj)
    rows = []
    for i, group in enumerate(layers[1:]):
        base = i * n
        goal = set(group)
        for u, row in enumerate(adj):
            if u in goal and i + 2 < len(layers):
                rows.append([(base + n + u, 0)])
            else:
                rows.append([(base + v, w) for v, w in row.items()])
    target = (len(layers) - 2) * n + layers[-1][0]
    source = layers[0][0]
    dist = [math.inf] * len(rows)
    dist[source] = 0
    queue = [(0, source)]
    while queue:
        d, u = heapq.heappop(queue)
        if d != dist[u]:
            continue
        if u == target:
            return d
        for v, w in rows[u]:
            if d + w < dist[v]:
                dist[v] = d + w
                heapq.heappush(queue, (d + w, v))
    return math.inf
