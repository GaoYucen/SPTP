"""Reproducible cost-only runs. Read --help for the supported inputs."""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
import sys
import time
import tracemalloc

from paper import distance
from sptp import Graph

METHODS = ("stage", "global", "dfts", "first_hit", "dfts_dense")


def synthetic(n, stages, width, count, seed):
    """A directed cycle ensures connectivity. Additional arcs have random weights."""
    if min(n, count, width) < 1 or stages < 0 or n < stages * width + 2:
        raise ValueError("disjoint groups require n >= stages * width + 2")
    rng = random.Random(seed)

    def edges():
        for u in range(n):
            yield u, (u + 1) % n, rng.randint(1, 20)
            for _ in range(2):
                yield u, rng.randrange(n), rng.randint(1, 100)

    graph = Graph(n, edges())
    queries = []
    for _ in range(count):
        order = rng.sample(range(n), stages * width + 2)
        groups = [order[i:i + width] for i in range(2, len(order), width)]
        queries.append((order[0], order[1], groups))
    return graph, queries


def road_queries(roads, orders, count, seed):
    """Parse space-delimited road records and tab-delimited ordered link groups.

    Retain only referenced link IDs in the lookup. No order IDs are exported.
    """
    with open(orders, encoding="utf-8") as f:
        rows = [line.split("\t")[2].strip() for line in f if line.strip()]
    if count > len(rows):
        raise ValueError("more queries requested than input rows")
    chosen = random.Random(seed).sample(rows, count)
    needed = {int(i) for row in chosen for i in row.replace(";", ",").split(",")}
    ids = {}
    links = {}
    with open(roads, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            labels, x, y, *_ = line.split()
            u = ids.setdefault(int(x), len(ids))
            v = ids.setdefault(int(y), len(ids))
            for key in map(int, labels.split(",")):
                if key in needed:
                    links[key] = (u, v)

    def edges():
        with open(roads, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    _, x, y, _, w, *_ = line.split()
                    yield ids[int(x)], ids[int(y)], float(w)
        for u in range(len(ids)):
            yield u, len(ids), 0

    graph = Graph(len(ids) + 1, edges())
    queries = []
    for row in chosen:
        groups = []
        for field in row.split(";"):
            group = dict.fromkeys(v for key in field.split(",") for v in links[int(key)])
            groups.append(list(group))
        queries.append((groups[0][0], len(ids), groups[1:]))
    return graph, queries


def run(graph, queries, memory=False, verify=False, methods=METHODS):
    for j, (s, t, groups) in enumerate(queries):
        result = {"case": j, "stages": len(groups)}
        observed = set()
        shift = j % len(methods)
        for name in methods[shift:] + methods[:shift]:
            if memory:
                tracemalloc.start()
            try:
                start = time.perf_counter()
                value = distance(graph, s, t, groups, name)
                elapsed = time.perf_counter() - start
                if memory:
                    elapsed = tracemalloc.get_traced_memory()[1] / 2**20
            finally:
                if memory:
                    tracemalloc.stop()
            result[name] = elapsed
            observed.add(value)
        if verify:
            observed.add(graph.solve(s, t, groups, "layered").cost)
        if len(observed) != 1:
            raise RuntimeError(f"distance disagreement on query {j}: {observed}")
        cost = observed.pop()
        result["cost"] = "unreachable" if cost == math.inf else cost
        yield result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", help="JSON problem instance, e.g. examples/tour.json")
    ap.add_argument("--roads", help="space-delimited directed road records")
    ap.add_argument("--orders", help="tab-delimited ordered link groups")
    ap.add_argument("--nodes", type=int, default=10000)
    ap.add_argument("--stages", type=int, default=6)
    ap.add_argument("--width", type=int, default=5)
    ap.add_argument("--count", type=int, default=3)
    ap.add_argument("--seed", type=int, default=4321)
    ap.add_argument("--memory", action="store_true", help="trace peak MiB instead of seconds")
    ap.add_argument("--verify", action="store_true", help="check against the path-returning layered solver")
    ap.add_argument("--explicit", action="store_true",
                    help="also build the full layered graph (can require many GiB)")
    args = ap.parse_args()
    methods = METHODS + (("explicit",) if args.explicit else ())
    if args.count < 1 or bool(args.roads) != bool(args.orders) or (args.input and args.roads):
        ap.error("use a positive count and choose either --input or both --roads and --orders")
    if args.input:
        with open(args.input, encoding="utf-8") as f:
            data = json.load(f)
        graph = Graph(data["n"], data["edges"])
        queries = [(data["source"], data["target"], data["groups"])] * args.count
    elif args.roads:
        graph, queries = road_queries(args.roads, args.orders, args.count, args.seed)
    else:
        graph, queries = synthetic(args.nodes, args.stages, args.width, args.count, args.seed)
    unit = "MiB" if args.memory else "s"
    rows = list(run(graph, queries, args.memory, args.verify, methods))
    out = csv.DictWriter(sys.stdout, fieldnames=["case", "stages", "cost", *methods])
    out.writeheader()
    out.writerows(rows)
    for name in methods:
        print(f"{name}: {statistics.mean(r[name] for r in rows):.6g} {unit}", file=sys.stderr)


if __name__ == "__main__":
    main()
