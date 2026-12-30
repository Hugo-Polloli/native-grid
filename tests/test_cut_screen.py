"""Independent graph enumerator for the two-edge cut screen."""

import numpy as np
from native_grid._cuts import CutTree, outage_witnesses


def raw_components(n, fr, to, ignored):
    adj = [[] for _ in range(n)]
    for k, (i, j) in enumerate(zip(fr, to)):
        if k not in ignored:
            adj[i].append(j)
            adj[j].append(i)
    left = set(range(n))
    groups = []
    while left:
        r = left.pop()
        q = [r]
        for x in q:
            for y in adj[x]:
                if y in left:
                    left.remove(y)
                    q.append(y)
        groups.append(set(q))
    return groups


def exhaustive_witnesses(n, fr, to, bus, loss, caps):
    groups = {}
    for k in range(len(fr)):

        def points(s, k=k):
            return bus[list(s)].sum(axis=0) - loss[
                [i for i, (l, r) in enumerate(zip(fr, to)) if i != k and l in s and r in s]
            ].sum(axis=0)

        witnesses = []
        for comp in raw_components(n, fr, to, {k}):
            witnesses.append((None, comp, points(comp), 0))
        for j in range(len(fr)):
            if j == k:
                continue
            pieces = raw_components(n, fr, to, {k, j})
            for side, endpoint in enumerate((fr[j], to[j])):
                region = next(s for s in pieces if endpoint in s)
                if {fr[j], to[j]} <= region:
                    continue
                witnesses.append((j, region, points(region), caps[j, side]))
        groups[k] = witnesses
    return groups


def compare(n, edges, rng):
    fr, to = np.array(edges, dtype=int).T
    tree = CutTree(n, fr, to)
    head = np.where(tree.is_tree, tree.descendant, tree.ancestor)
    orientation = (head == to).astype(int)
    buses = rng.integers(-300, 350, (n, 7), dtype=np.int64)
    loss = rng.integers(-70, 260, (len(fr), 7), dtype=np.int64)
    caps = rng.integers(30, 300, (len(fr), 2), dtype=np.int64)
    oracle_groups = exhaustive_witnesses(n, fr, to, buses, loss, caps)
    idx = np.arange(len(fr))
    limits = caps[idx[:, None], np.column_stack((orientation, 1 - orientation))]
    found = outage_witnesses(tree, buses, loss, limits)
    for i, wl in oracle_groups.items():
        expected = max(max(p - c) for _, _, p, c in wl)
        assert (i in found) == (expected > 0), (i, edges, wl, expected, found)
        if i not in found:
            continue
        j, side, direction, score, count = found[i]
        bus = side if j is None else (fr[j] if orientation[j] == side else to[j])
        match = [(p, c) for k, area, p, c in wl if k == j and bus in area and len(area) == count]
        assert len(match) == 1, (i, edges, expected, found[i])
        p, c = match[0]
        assert p[direction] == score and score - c == expected, (
            n,
            edges,
            i,
            expected,
            score - c,
            found[i],
            p[direction],
            tree.classes,
            tree.bridges,
        )


def test_best_post_outage_bound_matches_rebuilding_every_connected_component():
    rng = np.random.default_rng(20261230)
    # Nested cycles, repeated lines, shared articulation and a hanging tree.
    compare(9, [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 2), (0, 5), (5, 6), (5, 6), (5, 7), (7, 8)], rng)
    for n in range(2, 13):
        for _ in range(6):
            edges = [(j, int(rng.integers(j))) for j in range(1, n)]
            edges.extend(tuple(rng.choice(n, size=2, replace=False)) for _ in range(rng.integers(0, n + 1)))
            rng.shuffle(edges)
            compare(n, [pair if rng.random() < 0.5 else pair[::-1] for pair in edges], rng)


def test_long_ring_is_a_single_cut_class_without_recursion():
    n = 4096
    fr = np.arange(n)
    to = (fr + 1) % n
    tree = CutTree(n, fr, to)
    assert not len(tree.bridges) and len(tree.classes) == 1 and set(tree.classes[0]) == set(fr)
    bus = np.zeros((n, 2), dtype=np.int64)
    bus[0] = [120, -120]
    bus[n // 2] = [-120, 120]
    found = outage_witnesses(tree, bus, np.zeros_like(bus), np.full_like(bus, 100))
    assert len(found) == n and all(value == 120 for _, _, _, value, _ in found.values())
