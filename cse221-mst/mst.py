"""
CSE221 Discrete Mathematics - Small Project (Chapter 10, Project 10)
Minimum Spanning Tree for Campus Fibre-Optic Network Design.

Implements:
  * the weighted campus graph G = (V, E, w)
  * a plain (non-optimised) spanning tree found by depth-first search
  * Kruskal's algorithm (with a union-find / disjoint-set structure)
  * Prim's algorithm (with a binary heap)
  * exhaustive search over all spanning trees (verification only)
  * comparison of alternative network designs
Only the Python standard library is used.
"""
from itertools import combinations
import heapq

# --------------------------------------------------------------------------
# 1. Locations (vertices)
# --------------------------------------------------------------------------
LOCATIONS = {
    "DC": "Data Centre",
    "LIB": "Library",
    "ADM": "Administration",
    "ENG": "Engineering",
    "SCI": "Science Labs",
    "STU": "Student Centre",
    "DOR": "Dormitories",
    "SPO": "Sports Hall",
}

# --------------------------------------------------------------------------
# 2. Connection costs (edges), in thousands of euros (k EUR).
#    cost = trench length x cost per metre + fibre + termination, rounded.
#    Only physically feasible links are listed (roads/buildings block others).
# --------------------------------------------------------------------------
EDGES = [
    ("DC", "LIB", 12), ("DC", "ADM", 9),  ("DC", "ENG", 14),
    ("DC", "STU", 18), ("LIB", "ADM", 7), ("LIB", "STU", 6),
    ("LIB", "SCI", 11), ("ADM", "ENG", 10), ("ENG", "SCI", 5),
    ("SCI", "STU", 13), ("STU", "DOR", 8), ("SCI", "DOR", 15),
    ("DOR", "SPO", 4), ("STU", "SPO", 9), ("ENG", "SPO", 20),
]


def total(edges):
    return sum(w for _, _, w in edges)


def adjacency(vertices, edges):
    adj = {v: [] for v in vertices}
    for u, v, w in edges:
        adj[u].append((v, w))
        adj[v].append((u, w))
    return adj


def is_spanning_tree(vertices, tree):
    """A spanning tree has |V|-1 edges, is acyclic and connects all of V."""
    vertices = list(vertices)
    if len(tree) != len(vertices) - 1:
        return False
    uf = UnionFind(vertices)
    for u, v, _ in tree:
        if not uf.union(u, v):          # union fails -> cycle
            return False
    return len({uf.find(v) for v in vertices}) == 1


# --------------------------------------------------------------------------
# 3. Union-find (disjoint sets) used by Kruskal
# --------------------------------------------------------------------------
class UnionFind:
    def __init__(self, items):
        self.parent = {x: x for x in items}
        self.rank = {x: 0 for x in items}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]   # path halving
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False                                   # would form a cycle
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        return True


# --------------------------------------------------------------------------
# 4. A spanning tree (not necessarily minimal): depth-first search
# --------------------------------------------------------------------------
def dfs_spanning_tree(vertices, edges, root):
    adj = adjacency(vertices, edges)
    for v in adj:                       # visit neighbours alphabetically
        adj[v].sort()
    seen, tree, stack = {root}, [], [root]
    while stack:
        u = stack[-1]
        for v, w in adj[u]:
            if v not in seen:
                seen.add(v)
                tree.append((u, v, w))
                stack.append(v)
                break
        else:
            stack.pop()
    return tree


# --------------------------------------------------------------------------
# 5. Kruskal's algorithm
# --------------------------------------------------------------------------
def kruskal(vertices, edges, trace=None):
    uf = UnionFind(vertices)
    tree = []
    for u, v, w in sorted(edges, key=lambda e: (e[2], e[0], e[1])):
        accepted = uf.union(u, v)
        if trace is not None:
            trace.append((u, v, w, accepted))
        if accepted:
            tree.append((u, v, w))
            if len(tree) == len(vertices) - 1:
                break
    if len(tree) != len(vertices) - 1:
        raise ValueError("graph is disconnected: no spanning tree exists")
    return tree


# --------------------------------------------------------------------------
# 6. Prim's algorithm
# --------------------------------------------------------------------------
def prim(vertices, edges, root, trace=None):
    adj = adjacency(vertices, edges)
    in_tree, tree = {root}, []
    heap = [(w, root, v) for v, w in adj[root]]
    heapq.heapify(heap)
    while heap and len(in_tree) < len(vertices):
        w, u, v = heapq.heappop(heap)
        if v in in_tree:
            continue                     # edge would close a cycle
        in_tree.add(v)
        tree.append((u, v, w))
        if trace is not None:
            trace.append((u, v, w))
        for x, wx in adj[v]:
            if x not in in_tree:
                heapq.heappush(heap, (wx, v, x))
    if len(in_tree) != len(vertices):
        raise ValueError("graph is disconnected: no spanning tree exists")
    return tree


# --------------------------------------------------------------------------
# 7. Exhaustive search (verification only: O(C(|E|, |V|-1)))
# --------------------------------------------------------------------------
def all_spanning_trees(vertices, edges):
    n = len(vertices)
    return [list(c) for c in combinations(edges, n - 1)
            if is_spanning_tree(vertices, c)]


# --------------------------------------------------------------------------
# 8. Alternative designs for comparison
# --------------------------------------------------------------------------
def star_design(vertices, edges, hub):
    """Every building gets a direct link to the hub where such a link exists."""
    return [e for e in edges if hub in e[:2]]


def full_mesh(edges):
    return list(edges)


def shortest_path_tree(vertices, edges, root):
    """Dijkstra: each building reached by its cheapest path from the root."""
    adj = adjacency(vertices, edges)
    dist, via = {root: 0}, {}
    heap, done = [(0, root)], set()
    while heap:
        d, u = heapq.heappop(heap)
        if u in done:
            continue
        done.add(u)
        for v, w in adj[u]:
            if v not in dist or d + w < dist[v]:
                dist[v], via[v] = d + w, (u, v, w)
                heapq.heappush(heap, (d + w, v))
    return [via[v] for v in vertices if v != root], dist


def tree_path(tree, a, b):
    """Edges on the unique path between a and b in a tree."""
    adj = {}
    for u, v, w in tree:
        adj.setdefault(u, []).append((v, (u, v, w)))
        adj.setdefault(v, []).append((u, (u, v, w)))
    stack, prev = [a], {a: None}
    while stack:
        x = stack.pop()
        for y, e in adj.get(x, []):
            if y not in prev:
                prev[y] = (x, e)
                stack.append(y)
    path, x = [], b
    while prev[x] is not None:
        x, e = prev[x]
        path.append(e)
    return path


def mst_plus_redundancy(vertices, edges, tree):
    """Add the cheapest non-tree edge; it closes one cycle that survives any single cut on it."""
    used = {frozenset(e[:2]) for e in tree}
    extra = min((e for e in edges if frozenset(e[:2]) not in used), key=lambda e: (e[2], e[0], e[1]))
    cycle = tree_path(tree, extra[0], extra[1]) + [extra]
    return tree + [extra], extra, cycle


def path_cost_from(tree, vertices, root):
    return {v: total(tree_path(tree, root, v)) for v in vertices}


def fmt(tree):
    return ", ".join(f"{u}-{v}({w})" for u, v, w in tree)


def main():
    V, E = list(LOCATIONS), EDGES
    print(f"|V| = {len(V)}, |E| = {len(E)}, total cost of all links = {total(E)} k EUR\n")

    dfs = dfs_spanning_tree(V, E, "DC")
    print("DFS spanning tree :", fmt(dfs), "| cost", total(dfs), "| valid", is_spanning_tree(V, dfs))

    ktrace = []
    k = kruskal(V, E, ktrace)
    print("\nKruskal trace (edge, accepted?):")
    for i, (u, v, w, ok) in enumerate(ktrace, 1):
        print(f"  {i:2d}. {u}-{v} ({w:2d})  {'ACCEPT' if ok else 'reject (cycle)'}")
    print("Kruskal MST       :", fmt(k), "| cost", total(k))

    ptrace = []
    p = prim(V, E, "DC", ptrace)
    print("\nPrim trace from DC:")
    for i, (u, v, w) in enumerate(ptrace, 1):
        print(f"  {i}. add {v} via {u}-{v} ({w})")
    print("Prim MST          :", fmt(p), "| cost", total(p))

    trees = all_spanning_trees(V, E)
    costs = sorted(total(t) for t in trees)
    best = [t for t in trees if total(t) == costs[0]]
    print(f"\nExhaustive search : {len(trees)} spanning trees, min {costs[0]}, max {costs[-1]}, "
          f"#minimum trees = {len(best)}")

    star = star_design(V, E, "DC")
    print("\nStar from DC      :", fmt(star), "| cost", total(star),
          "| connects all?", len({x for e in star for x in e[:2]}) == len(V))

    spt, dist = shortest_path_tree(V, E, "DC")
    print("Shortest-path tree:", fmt(spt), "| cost", total(spt), "| valid", is_spanning_tree(V, spt))
    print("  path cost DC->v in SPT:", dist)
    print("  path cost DC->v in MST:", path_cost_from(k, V, "DC"))
    for name, t in [("DFS", dfs), ("MST", k), ("SPT", spt)]:
        pc = path_cost_from(t, V, "DC")
        print(f"  {name}: build {total(t)}, worst DC path {max(pc.values())}, mean DC path {sum(pc.values())/(len(V)-1):.1f}")

    red, extra, cycle = mst_plus_redundancy(V, E, k)
    print("MST + redundancy  : add", fmt([extra]), "| cost", total(red),
          "| cycle protects", fmt(cycle))
    print("Full mesh         : cost", total(E))
    print("Worst spanning tree cost:", costs[-1])


if __name__ == "__main__":
    main()
