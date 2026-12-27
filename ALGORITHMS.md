# Algorithm notes

## Problem and conventions

A tour is a directed walk. Given an ordered sequence of groups, select visits in that order. A walk may pass through other groups before their required turn. Costs are additive and nonnegative. The papers assume disjoint intermediate groups; for overlapping groups, this implementation allows nondecreasing visit indices (a single visit may satisfy consecutive groups containing the same vertex).

Let $A_0 = \{s\}$, $A_1, \dots, A_l$ be the required groups, and $A_{l+1} = \{t\}$. Let $\delta$ be the ordinary directed shortest-path distance, with $\infty$ for an unreachable pair. Write $D_0(s) = 0$. At a member $v \in A_i$, the optimal prefix has cost

$$D_i(v) = \min_{u \in A_{i-1}} \left( D_{i-1}(u) + \delta(u, v) \right).$$

Any feasible prefix has a previous selected vertex $u$, so cutting at $u$ gives a lower bound by the right-hand side. Conversely, a minimizing prefix followed by a shortest segment is feasible, including a zero-length segment at a shared vertex.

## Stage Dijkstra

Each round starts with an empty settled set and seeds a multi-source priority queue with the finite costs of the previous group. This is equivalent to running Dijkstra from a virtual source with nonnegative arcs to those vertices. The first valid extraction finalizes a distance. Each round terminates once all current candidates are settled or the queue is exhausted; if only a subset of candidates is reachable, the search continues from the reachable subset, and returns infinity if no candidate in the current group is reachable. Predecessors are stored when a witness walk is requested.

## Global Dijkstra

Use state $(i, u)$ to represent completing $i$ groups and currently standing at vertex $u$. Within each layer, an original arc preserves $i$. Whenever a goal vertex $u$ settles at layer $i$ (before the final target), a zero-cost transition enqueues the successor state $(i + 1, u)$. Reaching the final destination after all required groups terminates the search. This layered state space has the same optimum as the ordered walk by inserting or erasing zero-cost layer transitions.

To justify closing a prefix of layers, consider the first closure. All vertices on its exit boundary have their exact distances by Dijkstra, and each has already offered the corresponding zero-cost transition. Any remaining path from a closed layer to the terminal must cross this same boundary, so its prefix can be replaced by one of the settled prefixes at no increase in cost. Keeping the offered labels therefore preserves an optimal completion. Applying the same argument inductively handles later closures, and stale entries from closed layers are safely ignored.

## Reference baselines

A first-hit reduction consumes a group at the earliest possible visit, since moving a chosen visit earlier along a fixed walk cannot invalidate subsequent selections. The `layered` and `multiheap` solvers use this implicit product graph, and the `--explicit` benchmark materializes it in memory. The frontier baselines (`dfts`, `dfts_dense`, `first_hit`) close completed prefixes and compare either the minimum among stage-specific heap heads or the minimum in one shared heap, advancing a goal state only upon settlement to preserve optimality.

## Complexity and scope

For a simple graph with $n$ vertices, $m$ arcs, and $k = l + 1$ searches, the path-returning Stage implementation takes $O(k(n + m) \log(n + 1))$ time, and Global takes $O(k(n + m) \log(kn + 1))$ time. Each settles a state at most once and stores $O(kn)$ auxiliary words including predecessors. To bound lazy heap growth, a heap exceeding twice its state capacity is rebuilt with current entries only; each rebuild removes at least one capacity of stale entries, so total rebuilding work is linear in pushes. Membership and label dictionaries assume expected constant-time access, and input storage is separate.

The cost-only dense benchmark uses NumPy label arrays and standard lazy heaps without compaction. Its pending queue takes $O(m + n)$ space in a single stage or $O(k(m + n))$ globally, which is $O(kn)$ on sparse road networks. An explicitly replicated adjacency list takes $O(k(n + m))$ space, whereas the implicit solvers avoid replicating adjacency lists entirely.

Practical runtime depends on search exploration, memory layout, heap overhead, and whether predecessors are stored. Global Dijkstra can terminate early before exhausting high-cost candidates in earlier stages.
