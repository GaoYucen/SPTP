# Shortest Path Tour Problem (SPTP)

Reference implementation for two papers by Yucen Gao and coauthors:

- [Algorithms for Shortest Path Tour Problem in Large-Scale Road Network](https://doi.org/10.1007/978-3-031-49193-1_26) · COCOON 2023
- [Algorithms for Shortest Path Tour Problem](https://doi.org/10.1016/j.tcs.2025.115428) · Theoretical Computer Science, 2025

This release implements Stage Dijkstra and Global Dijkstra along with reference baselines, independent verification tests, and benchmarking scripts. It includes a small example and a synthetic generator. Private road networks and trip records are excluded from the release.

## Run a query

Use Python 3.10 or later. The path solver uses only the Python standard library.

```sh
python3 sptp.py examples/tour.json --method global
python3 sptp.py examples/tour.json --method stage
```

Both commands return cost **6** and path **[0, 2, 4, 5]**. The direct arc from 0 to 5 is cheaper but skips both required groups.

```python
from sptp import Graph

g = Graph(4, [(0, 1, 10), (0, 2, 1), (2, 1, 1), (1, 3, 1)])
result = g.solve(0, 3, [[1]], method="global")
assert result.cost == 3
assert result.path == (0, 2, 1, 3)
```

The JSON fields are `n`, `edges` (directed triples of tail, head and weight), `source`, `target` and `groups` (ordered arrays of candidate vertices). Vertex IDs are integers from 0 through n−1. Use finite nonnegative weights. Integer costs are preferred for exact comparisons. Keep benchmarks within the exact integer range of float64.

A feasible walk visits at least one member of every required group in sequence. It may revisit a vertex, traverse a later group early without counting it, or end at the source. The papers assume disjoint intermediate groups; as an extension, this implementation also allows one visit to satisfy consecutive groups containing the same vertex. Empty groups are rejected. Unreachable queries return an empty path with infinite cost in Python and null cost in JSON. Multiple shortest walks can give different valid witnesses.

## Tests and benchmarks

NumPy is required for the benchmark and full test suite. Tests use independent Floyd–Warshall distances and enumeration of group choices on small graphs.

```sh
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s tests -v
python3 benchmark.py --input examples/tour.json --verify --explicit
python3 benchmark.py --nodes 10000 --stages 6 --width 5 --count 10 --seed 4321 --verify
python3 benchmark.py --nodes 10000 --stages 6 --width 5 --count 10 --seed 4321 --memory
```

The synthetic generator uses a directed cycle and random additional arcs to test scaling without requiring external road networks. Groups, source, and destination are sampled without replacement. A disjoint instance requires at least `stages * width + 2` vertices.

The benchmark writes paired per-query CSV to stdout and means to stderr. It rotates method order. Loading and verification are outside each timing interval. Use separate invocations for seconds and peak allocation in MiB. Peak allocation uses Python `tracemalloc` and excludes the preloaded graph (distinct from process RSS). For timing studies, use an idle machine and repeat the runs.

| Command or mode | Description |
|---|---|
| sptp.py · stage, global | Return a walk and its cost using sparse labels and predecessors |
| sptp.py · layered, multiheap | First-hit product states without prefix pruning, with one or multiple queues |
| benchmark.py · stage, global | Cost-only kernels with dense NumPy distance arrays |
| benchmark.py · dfts | Multi-frontier approach of Bhat and Rouskas (ICCCN 2017, Algorithm 2), using separate heaps and settled sets |
| benchmark.py · dfts_dense | Same frontier scheme with dense tentative distances to suppress dominated pushes |
| benchmark.py · first_hit | Single-heap control for the same first-hit rule |
| benchmark.py · --explicit | Materialize a layered graph before running Dijkstra (memory grows with the replicated graph) |
| benchmark.py · --verify | Cross-check all reported costs against the path-returning layered solver |

## Running on compatible road files

For data that you have permission to use, two text files are supported. Each space-delimited road row has comma-separated link IDs, a tail ID, a head ID, an unused field and a weight. Extra columns are ignored. The third tab-delimited column of each order contains semicolon-separated stages of comma-separated link IDs. No header is expected. See the fixtures in `tests/test_input.py`.

The adapter takes the first link's tail as the driver position, expands each later group into the unique endpoints of its links, and adds a zero-cost sink after the final service group. Candidate groups are supplied by the input. For parallel arcs, `Graph` retains the cheapest weight.

```sh
python3 benchmark.py --roads road.txt --orders orders.txt --count 100 --seed 4321 --verify
python3 benchmark.py --roads road.txt --orders orders.txt --count 1 --seed 4321 --memory
```

The second command randomly samples one case; to measure a specific case, provide a single-row order file.

## Documentation & Citation

- See [algorithm notes](ALGORITHMS.md) for problem conventions, invariants, complexity analysis, and implementation details.
- Cost-only and path-returning kernels use different data structures and allocation patterns; timing and peak memory depend on graph structure, representation, and hardware.
- Bibliographic entries are in [CITATION.bib](CITATION.bib).
