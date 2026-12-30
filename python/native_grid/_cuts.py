"""Spanning-tree coordinates for single- and two-branch cuts of a connected multigraph."""

from __future__ import annotations

import numpy as np


class CutTree:
    """Group edge pairs that cut the graph without enumerating the pairs.

    In an undirected depth-first tree, every chord connects an ancestor to a
    descendant. Label each tree edge by the set of chord cycles containing it.
    A chord labels itself. Equal nonempty sets characterize a two-edge cut:
    each cycle traverses either both edges or neither. An empty set marks a
    bridge. We only need the cardinality and deepest crossing ancestor to
    compare nested sets. Equal nonempty sets cannot occur in disjoint subtrees.
    """

    def __init__(self, n, fr, to):
        adj = [[] for _ in range(n)]
        for k, (i, j) in enumerate(zip(fr, to)):
            adj[i].append((j, k))
            adj[j].append((i, k))
        parent = [-1] * n
        tree = [-1] * n
        depth = [0] * n
        ancestor = np.full(len(fr), -1, dtype=int)
        descendant = np.full(len(fr), -1, dtype=int)
        count = [0] * n
        chord_sum = [0] * n
        chords = [[] for _ in range(n)]
        parent[0] = 0
        order = [0]
        stack = [(0, iter(adj[0]))]
        while stack:
            i, edges = stack[-1]
            for j, k in edges:
                if k == tree[i]:
                    continue
                if parent[j] < 0:
                    parent[j], tree[j], depth[j] = i, k, depth[i] + 1
                    ancestor[k], descendant[k] = i, j
                    order.append(j)
                    stack.append((j, iter(adj[j])))
                    break
                if depth[j] < depth[i]:
                    ancestor[k], descendant[k] = j, i
                    count[i] += 1
                    count[j] -= 1
                    chord_sum[i] += k
                    chord_sum[j] -= k
                    chords[j].append(i)
            else:
                stack.pop()
        if len(order) != n or (ancestor < 0).any():
            raise ValueError("the cut test requires one connected component without self loops")

        # Process deeper chord starts first. Once an edge has a deepest
        # start, subsequent walks jump over it by compressing the path.
        skip = list(range(n))

        def find(v):
            while v != skip[v]:
                skip[v] = skip[skip[v]]
                v = skip[v]
            return v

        deepest = [-1] * n
        size = np.ones(n, dtype=int)
        for i in reversed(order):
            for end in chords[i]:
                v = find(end)
                while depth[v] > depth[i]:
                    deepest[v] = depth[i]
                    skip[v] = find(parent[v])
                    v = skip[v]
            if i:
                j = parent[i]
                count[j] += count[i]
                chord_sum[j] += chord_sum[i]
                size[j] += size[i]

        # For nested tree edges e above f, all chords crossing f also
        # cross e iff every start is strictly above e's lower endpoint.
        # Equal cardinality then implies equality. A single crossing
        # chord closes its class in the reverse tree direction.
        active = {}
        groups = []
        bridges = []
        for pos, i in enumerate(order[1:], 1):
            c = count[i]
            if c == 0:
                bridges.append(tree[i])
                continue
            path = active.setdefault(c, [])
            while path and path[-1][0] <= pos:
                path.pop()
            if path and path[-1][1] > deepest[i]:
                group = path[-1][2]
            else:
                group = []
                groups.append((group, chord_sum[i] if c == 1 else None))
            group.append(tree[i])
            path.append((pos + size[i], depth[i], group))
        self.classes = [g + ([k] if k is not None else []) for g, k in groups if len(g) > 1 or k is not None]
        self.bridges = np.asarray(bridges, dtype=int)
        self.ancestor, self.descendant = ancestor, descendant
        self.order, self.parent, self.tree, self.size = order, parent, tree, size
        self.is_tree = np.zeros(len(fr), dtype=bool)
        self.is_tree[tree[1:]] = True

    def subtree_sums(self, bus, edge):
        """Sum bus injections minus losses on all and only internal edges."""
        sub = bus.copy()
        # A chord with its upper endpoint in a subtree has both ends in it.
        np.add.at(sub, self.ancestor, -edge)
        for j in reversed(self.order[1:]):
            sub[self.parent[j]] += sub[j]
        return sub


def _bridge_maxima(tree, value):
    """Argmax over proper descendant, path and disjoint bridges.

    value[e, side, k] is a directional score. The last row is a
    negative sentinel, indexed by -1. No edge can compete with itself.
    """
    n = len(tree.order)
    rows, columns = np.indices(value.shape[1:])

    def better(a, b):
        return np.where(value[a, rows, columns] >= value[b, rows, columns], a, b)

    bridge = np.full(len(value), -1, dtype=np.int32)
    bridge[tree.bridges] = tree.bridges
    incident = bridge[tree.tree]
    path = np.full((n, *value.shape[1:]), -1, dtype=np.int32)
    below = np.full_like(path, -1)
    outside = np.full_like(path, -1)
    children = [[] for _ in range(n)]
    for v in tree.order[1:]:
        p = tree.parent[v]
        children[p].append(v)
        path[v] = better(path[p], incident[v])
    for v in reversed(tree.order[1:]):
        p = tree.parent[v]
        below[p] = better(below[p], better(below[v], incident[v]))
    # An incomparable bridge belongs to a sibling subtree at some level.
    for p in tree.order:
        siblings = children[p]
        if len(siblings) == 1:
            outside[siblings[0]] = outside[p]
            continue
        best = outside[p]
        for v in siblings:
            outside[v] = best
            best = better(best, better(below[v], incident[v]))
        best = -1
        for v in reversed(siblings):
            outside[v] = better(outside[v], best)
            best = better(best, better(below[v], incident[v]))
    return path, below, outside


def outage_witnesses(tree, bus, losses, caps):
    """Strongest detected imbalance or surviving bridge conflict per outage.

    Values are integer outward bounds in a common power unit. caps[:, 0]
    belongs to the head of the oriented edge (down in the DFS tree, up
    on a chord). A surviving edge j separates two regions. The projected
    lower bounds on the head and tail sides are A[j] and B[j] plus offsets
    depending only on the failed edge and its relative position.
    """
    n, k = bus.shape
    m = len(losses)
    sub = tree.subtree_sums(bus, losses)
    total = sub[0]
    t = tree.is_tree
    size = np.where(t, tree.size[tree.descendant], 0)
    # The closing chord has no subtree. Defining F=L there gives the
    # same segment formula even for a two-parallel-line circuit.
    f = np.where(t[:, None], sub[tree.descendant], losses)
    value = np.full((m + 1, 2, k), -(2**61), dtype=np.int64)
    value[:-1, 0] = f - caps[:, 0, None]
    value[:-1, 1] = losses - f - caps[:, 1, None]
    best = np.zeros(m, dtype=np.int64)
    found = {}
    column = np.arange(k)

    def balance(i, values, count, root):
        direction = int(values.argmax())
        if values[direction] > best[i]:
            best[i] = values[direction]
            found[i] = (None, root, direction, int(values[direction]), int(count))

    def consider(i, records, head, tail, nhead, ntail):
        for side, offset, num in ((0, head, nhead), (1, tail, ntail)):
            ids = records[side]
            scores = value[ids, side, column] + offset
            direction = int(scores.argmax())
            if scores[direction] > best[i]:
                j = int(ids[direction])
                count = num + (size[j] if side == 0 else -size[j])
                if j < 0 or j == i or not 0 < count < n:
                    raise ValueError("invalid cut witness")
                best[i] = scores[direction]
                found[i] = (j, side, direction, int(best[i] + caps[j, side]), int(count))

    # A removed bridge creates two islands. An ordinary removal leaves
    # all buses together and removes its loss from the total.
    islanding = np.zeros(m, dtype=bool)
    islanding[tree.bridges] = True
    for i in range(m):
        if islanding[i]:
            balance(i, f[i], size[i], tree.descendant[i])
            balance(i, total - f[i] + losses[i], n - size[i], tree.ancestor[i])
        else:
            balance(i, total + losses[i], n, 0)
    # A surviving original bridge either bounds the same set of buses,
    # loses one internal loss, or loses the island detached by the outage.
    if len(tree.bridges):
        path, below, outside = _bridge_maxima(tree, value)
        for i, v in enumerate(tree.descendant):
            if islanding[i]:
                other = losses[i] - f[i]
                consider(i, path[tree.parent[v]], other, total, -size[i], n)
                consider(i, below[v], 0, f[i], 0, size[i])
                consider(i, outside[v], 0, total + other, 0, n - size[i])
            else:
                consider(i, path[v], losses[i], total, 0, n)
                consider(i, below[v], 0, total + losses[i], 0, n)
                consider(i, outside[v], 0, total + losses[i], 0, n)
    # A non-bridge becomes a bridge exactly when it was paired in a
    # two-edge cut with the removed edge. For i before j around the
    # class, the intervening segment has sum F[i] - F[j] + L[j].
    # Prefix/suffix maxima avoid quadratically many pairs on a ring.
    rows, cols = np.indices((2, k))
    for group in tree.classes:
        for forward in (True, False):
            records = np.full((2, k), -1, dtype=np.int32)
            for i in group if forward else reversed(group):
                if forward:
                    consider(i, records, losses[i] - f[i], total + f[i], -size[i], n + size[i])
                else:
                    consider(i, records, total - f[i] + losses[i], f[i], n - size[i], size[i])
                records[value[i] > value[records, rows, cols]] = i
    return found
