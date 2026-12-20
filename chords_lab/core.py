"""Exact small-scale simulation of chord-light graphs (arXiv:2612.28629).

A graph is *chord-light* if every cycle has fewer chords than vertices.
``f(n)`` is the maximum number of edges in an ``n``-vertex chord-light
graph; Wang (2026) proved ``f(n) = Theta(A(n)/log A(n)) * n`` for the
inverse Ackermann function ``A``, disproving the conjecture ``f(n)=O(n)``.

Graphs are adjacency bitmasks: ``adj[v]`` is an int whose bit ``u`` is set
iff ``{u, v}`` is an edge.  Pure standard library.
"""

import itertools
import math
import random
from collections import Counter, deque
from fractions import Fraction

# --------------------------------------------------------------------------
# Basic graph constructors
# --------------------------------------------------------------------------


def from_edges(n, edges):
    adj = [0] * n
    for a, b in edges:
        if a == b:
            raise ValueError("loop")
        adj[a] |= 1 << b
        adj[b] |= 1 << a
    return adj


def edges_of(adj):
    n = len(adj)
    return [(a, b) for a in range(n) for b in range(a + 1, n) if adj[a] >> b & 1]


def edge_count(adj):
    return sum(a.bit_count() for a in adj) // 2


def degrees(adj):
    return [a.bit_count() for a in adj]


def complete(n):
    return [(1 << n) - 1 ^ (1 << v) for v in range(n)]


def complete_bipartite(a, b):
    n = a + b
    adj = [0] * n
    for i in range(a):
        for j in range(b):
            adj[i] |= 1 << (a + j)
            adj[a + j] |= 1 << i
    return adj


def cycle_graph(n):
    return from_edges(n, [(i, (i + 1) % n) for i in range(n)])


def wheel(n):
    """Hub 0 joined to a rim cycle on 1..n-1 (n vertices total)."""
    edges = [(0, i) for i in range(1, n)]
    edges += [(i, 1 + i % (n - 1)) for i in range(1, n)]
    return from_edges(n, edges)


def petersen():
    edges = [(i, (i + 1) % 5) for i in range(5)]
    edges += [(5 + i, 5 + (i + 2) % 5) for i in range(5)]
    edges += [(i, 5 + i) for i in range(5)]
    return from_edges(10, edges)


def join_core(core_adj, b, neighbourhoods=None):
    """Core graph on vertices 0..a-1 plus ``b`` independent vertices.

    Each new vertex ``a+j`` is joined to the core vertices in
    ``neighbourhoods[j]`` (default: all of them).
    """
    a = len(core_adj)
    n = a + b
    adj = list(core_adj) + [0] * b
    for j in range(b):
        nb = range(a) if neighbourhoods is None else neighbourhoods[j]
        for v in nb:
            adj[a + j] |= 1 << v
            adj[v] |= 1 << (a + j)
    return adj


def join_path3(b):
    """Path on 3 core vertices joined completely to ``b`` independent ones.

    ``n = b+3`` vertices, ``3b+2 = 3n-7`` edges; chord-light for every b.
    """
    core = from_edges(3, [(0, 1), (1, 2)])
    return join_core(core, b)


def random_graph(n, p, rng):
    edges = [(a, b) for a in range(n) for b in range(a + 1, n) if rng.random() < p]
    return from_edges(n, edges)


def random_regularish(n, avg_deg, rng):
    return random_graph(n, avg_deg / (n - 1), rng)


# --------------------------------------------------------------------------
# Cycles and chords: two independent oracles
# --------------------------------------------------------------------------


def all_cycles(n):
    """All simple cycles as canonical vertex tuples (each cycle once)."""
    out = []
    for length in range(3, n + 1):
        for verts in itertools.combinations(range(n), length):
            first, rest = verts[0], verts[1:]
            for perm in itertools.permutations(rest):
                if perm[0] > perm[-1]:
                    continue
                out.append((first,) + perm)
    return out


def cycle_chords(adj, cyc):
    length = len(cyc)
    cyc_edges = set()
    for i in range(length):
        a, b = cyc[i], cyc[(i + 1) % length]
        cyc_edges.add((min(a, b), max(a, b)))
    chords = 0
    for a, b in itertools.combinations(sorted(cyc), 2):
        if (a, b) not in cyc_edges and (adj[a] >> b & 1):
            chords += 1
    return chords


def is_cycle(adj, cyc):
    length = len(cyc)
    return all(adj[cyc[i]] >> cyc[(i + 1) % length] & 1 for i in range(length))


def worst_cycle_bruteforce(adj):
    """Oracle 1: enumerate every simple cycle.

    Returns ``(excess, cycle, chords)`` maximising ``chords - length``,
    or ``(None, None, None)`` if the graph is acyclic.
    """
    n = len(adj)
    best = (None, None, None)
    for cyc in all_cycles(n):
        if not is_cycle(adj, cyc):
            continue
        chords = cycle_chords(adj, cyc)
        excess = chords - len(cyc)
        if best[0] is None or excess > best[0]:
            best = (excess, cyc, chords)
    return best


def subset_edge_counts(adj):
    """``counts[W]`` = number of induced edges on vertex mask ``W``."""
    n = len(adj)
    counts = [0] * (1 << n)
    for mask in range(1, 1 << n):
        low = mask & -mask
        v = low.bit_length() - 1
        rest = mask ^ low
        counts[mask] = counts[rest] + (adj[v] & rest).bit_count()
    return counts


def hamiltonian_cycle(adj, mask):
    """A Hamiltonian cycle of the induced subgraph on ``mask``, or None.

    Held-Karp style DP over subsets; exact.
    """
    verts = [v for v in range(len(adj)) if mask >> v & 1]
    length = len(verts)
    if length < 3:
        return None
    idx = {v: i for i, v in enumerate(verts)}
    start = verts[0]
    # dp[m] = bitmask of possible endpoints of a path from start covering m;
    # parent[(m, end)] = previous endpoint, for reconstruction.
    dp = [0] * (1 << length)
    dp[1] = 1
    parent = {}
    for m in range(1 << length):
        ends = dp[m]
        if not ends:
            continue
        for ei in range(length):
            if not (ends >> ei & 1):
                continue
            v = verts[ei]
            for w in verts:
                wi = idx[w]
                if m >> wi & 1:
                    continue
                if adj[v] >> w & 1:
                    nm = m | (1 << wi)
                    if not (dp[nm] >> wi & 1):
                        parent[(nm, wi)] = ei
                    dp[nm] |= 1 << wi
    full = (1 << length) - 1
    ends = dp[full]
    for ei in range(1, length):
        if ends >> ei & 1 and (adj[verts[ei]] >> start & 1):
            # reconstruct
            path_idx = [ei]
            m = full
            cur = ei
            while m != 1:
                prev = parent[(m, cur)]
                m ^= 1 << cur
                cur = prev
                path_idx.append(cur)
            path_idx.reverse()
            return tuple(verts[i] for i in path_idx)
    return None


def has_hamiltonian_cycle(adj, mask):
    """Existence of a Hamiltonian cycle on ``mask`` (DFS + Warnsdorff
    ordering; much faster than DP on dense graphs, exact)."""
    verts = [v for v in range(len(adj)) if mask >> v & 1]
    length = len(verts)
    if length < 3:
        return False
    # Necessary: minimum degree >= 2 inside mask, and connected.
    for v in verts:
        if (adj[v] & mask).bit_count() < 2:
            return False
    seen = 1 << verts[0]
    stack = [verts[0]]
    while stack:
        v = stack.pop()
        nb = adj[v] & mask & ~seen
        while nb:
            low = nb & -nb
            u = low.bit_length() - 1
            seen |= low
            stack.append(u)
            nb ^= low
    if seen != mask:
        return False
    start = verts[0]
    path = [start]

    def dfs(v, used):
        if len(path) == length:
            return bool(adj[v] >> start & 1)
        cands = [
            u for u in verts if not (used >> u & 1) and (adj[v] >> u & 1)
        ]
        cands.sort(key=lambda u: (adj[u] & mask & ~used).bit_count())
        for u in cands:
            path.append(u)
            if dfs(u, used | (1 << u)):
                return True
            path.pop()
        return False

    return dfs(start, 1 << start)


def worst_cycle_subset(adj):
    """Oracle 2: subset-density + Hamiltonian DP.

    A cycle on vertex set ``W`` (``|W| = l``) has ``e(W) - l`` chords, so
    it is chord-heavy iff ``e(W) >= 2l`` and ``G[W]`` has a Hamiltonian
    cycle.  Returns ``(excess, cycle, chords)`` maximising
    ``chords - length = e(W) - 2l`` over Hamiltonian ``W``.
    """
    n = len(adj)
    counts = subset_edge_counts(adj)
    best = (None, None, None)
    # Visit subsets in decreasing excess order; only run the DP when
    # the subset could beat the incumbent.
    cand = [
        (counts[mask] - 2 * mask.bit_count(), mask)
        for mask in range(1 << n)
        if mask.bit_count() >= 3
    ]
    cand.sort(reverse=True)
    for excess, mask in cand:
        if best[0] is not None and excess <= best[0]:
            break
        cyc = hamiltonian_cycle(adj, mask)
        if cyc is not None:
            best = (excess, cyc, counts[mask] - mask.bit_count())
    return best


def is_chord_light(adj):
    """Fast check: only dense subsets (e(W) >= 2|W|) can be heavy."""
    n = len(adj)
    counts = subset_edge_counts(adj)
    for mask in range(1 << n):
        length = mask.bit_count()
        if length >= 5 and counts[mask] >= 2 * length:
            if has_hamiltonian_cycle(adj, mask):
                return False
    return True


def max_chord_ratio(adj):
    """Maximum of chords/length over all cycles, as a Fraction (or None)."""
    n = len(adj)
    counts = subset_edge_counts(adj)
    best = None
    for mask in range(1 << n):
        length = mask.bit_count()
        if length < 3:
            continue
        ratio = Fraction(counts[mask] - length, length)
        if best is not None and ratio <= best:
            continue
        if hamiltonian_cycle(adj, mask) is not None:
            best = ratio
    return best


def dense_subsets(adj):
    """Vertex masks W with e(W) >= 2|W| (necessary for a heavy cycle)."""
    counts = subset_edge_counts(adj)
    return [
        mask
        for mask in range(1 << len(adj))
        if mask.bit_count() >= 3 and counts[mask] >= 2 * mask.bit_count()
    ]


def density_excess(adj):
    """max_W e(W) - 2|W| over |W| >= 3 (subset-density oracle)."""
    counts = subset_edge_counts(adj)
    return max(
        counts[mask] - 2 * mask.bit_count()
        for mask in range(1 << len(adj))
        if mask.bit_count() >= 3
    )


# --------------------------------------------------------------------------
# Exact extremal numbers at small n
# --------------------------------------------------------------------------


def pairs(n):
    return [(a, b) for a in range(n) for b in range(a + 1, n)]


_SUBSET_PAIR_MASKS = {}


def _subset_pair_masks(n, min_size):
    key = (n, min_size)
    if key not in _SUBSET_PAIR_MASKS:
        ps = pairs(n)
        pidx = {p: i for i, p in enumerate(ps)}
        out = []
        for mask in range(1 << n):
            length = mask.bit_count()
            if length < min_size:
                continue
            pm = 0
            verts = [v for v in range(n) if mask >> v & 1]
            for a, b in itertools.combinations(verts, 2):
                pm |= 1 << pidx[(a, b)]
            out.append((mask, length, pm))
        out.sort(key=lambda item: -item[1])
        _SUBSET_PAIR_MASKS[key] = out
    return _SUBSET_PAIR_MASKS[key]


def adj_from_mask(n, mask):
    ps = pairs(n)
    return from_edges(n, [ps[i] for i in range(len(ps)) if mask >> i & 1])


def is_chord_light_mask(n, mask):
    """Chord-light check directly on an edge mask over ``pairs(n)``.

    Only subsets of size >= 5 can be dense (e(W) >= 2|W|), so this is
    a few dozen popcounts for n <= 8.
    """
    adj = None
    for w_mask, length, pm in _subset_pair_masks(n, 5):
        if (mask & pm).bit_count() >= 2 * length:
            if adj is None:
                adj = adj_from_mask(n, mask)
            if has_hamiltonian_cycle(adj, w_mask):
                return False
    return True


def density_excess_mask(n, mask):
    return max(
        (mask & pm).bit_count() - 2 * length
        for _, length, pm in _subset_pair_masks(n, 3)
    )


def enumerate_light(n):
    """Full enumeration of labelled graphs (feasible for n <= 6).

    Returns ``(f, extremal_masks, light_by_edges, density_counterexamples)``
    where a density counterexample is a graph whose chord-lightness
    disagrees with ``e(W) <= 2|W|-1`` for all ``W``.
    """
    ps = pairs(n)
    light_by_edges = Counter()
    extremal = []
    f = -1
    counterexamples = 0
    for mask in range(1 << len(ps)):
        light = is_chord_light_mask(n, mask)
        density_ok = density_excess_mask(n, mask) < 0
        if light != density_ok:
            counterexamples += 1
        if light:
            e = mask.bit_count()
            light_by_edges[e] += 1
            if e > f:
                f, extremal = e, [mask]
            elif e == f:
                extremal.append(mask)
    return f, extremal, light_by_edges, counterexamples


def extremal_count(n, f):
    """Count labelled chord-light graphs with ``f`` edges, and check that
    no graph with ``f+1`` edges is chord-light.  Returns
    ``(count_f, count_f_plus_1_light)``."""
    ps = pairs(n)
    count_f = 0
    for combo in itertools.combinations(range(len(ps)), f):
        mask = 0
        for i in combo:
            mask |= 1 << i
        if is_chord_light_mask(n, mask):
            count_f += 1
    count_plus = 0
    for combo in itertools.combinations(range(len(ps)), f + 1):
        mask = 0
        for i in combo:
            mask |= 1 << i
        if is_chord_light_mask(n, mask):
            count_plus += 1
    return count_f, count_plus


def degree_sequence(adj):
    return tuple(sorted(degrees(adj), reverse=True))


def minimal_bad_graphs(n):
    """Labelled graphs on n vertices that are not chord-light but become
    chord-light after deleting any single edge.  Returns list of masks."""
    ps = pairs(n)
    out = []
    for mask in range(1 << len(ps)):
        if is_chord_light_mask(n, mask):
            continue
        if all(
            is_chord_light_mask(n, mask ^ (1 << i))
            for i in range(len(ps))
            if mask >> i & 1
        ):
            out.append(mask)
    return out


# --------------------------------------------------------------------------
# Constructions and thresholds
# --------------------------------------------------------------------------


def bipartite_light_threshold(a_max=9, b_max=12):
    """Table: is K_{a,b} chord-light?"""
    return {
        (a, b): is_chord_light(complete_bipartite(a, b))
        for a in range(1, a_max + 1)
        for b in range(1, b_max + 1)
    }


def forest_core_degree3_light(core_edges, a, neighbourhoods):
    """Join of a forest core with independent vertices of degree <= 3.

    Theorem (checked in tests): always chord-light.  A cycle meeting the
    core in ``s`` vertices and the independent part in ``t <= s`` vertices
    has at most ``(s-1) + 3t`` induced edges, hence at most
    ``2t-1 < s+t`` chords.
    """
    core = from_edges(a, core_edges)
    adj = join_core(core, len(neighbourhoods), neighbourhoods)
    return is_chord_light(adj)


def greedy_degree_d_bipartite(core_size, d, rng, max_b=400):
    """Greedily add right vertices of degree ``d`` (random neighbourhoods
    in a core of ``core_size`` left vertices, no edges inside parts)
    while the bipartite graph stays chord-light.

    Returns ``(b_added, neighbourhoods)``.  For d <= 3 with a forest core
    this never stops; for d = 4 it stops quickly -- the finite shadow of
    the paper's recursive construction.
    """
    neighbourhoods = []
    failures = 0
    # Exact subset oracle: keep total vertices <= 16.
    max_b = min(max_b, 16 - core_size)
    while len(neighbourhoods) < max_b and failures < 300:
        nb = tuple(sorted(rng.sample(range(core_size), d)))
        trial = neighbourhoods + [nb]
        if bipartite_degree_d_light(core_size, trial):
            neighbourhoods = trial
            failures = 0
        else:
            failures += 1
    return len(neighbourhoods), neighbourhoods


def bipartite_degree_d_light(core_size, neighbourhoods):
    """Exact chord-light check for a bipartite graph with independent
    core (left) and right vertices of degree <= 4.

    A heavy cycle has equally many left/right vertices ``t`` and at
    least ``4t`` induced edges; since each right vertex has degree
    <= 4, equality must hold: every right vertex on the cycle has its
    whole neighbourhood inside the ``t`` left vertices.  So it suffices
    to test, for each left set ``S`` of size ``t >= 4``, whether ``t``
    of the neighbourhoods contained in ``S`` span a Hamiltonian cycle.
    (For degree <= 3 the graph is always chord-light.)
    """
    if all(len(nb) <= 3 for nb in neighbourhoods):
        return True
    if any(len(nb) > 4 for nb in neighbourhoods):
        adj = join_core([0] * core_size, len(neighbourhoods), neighbourhoods)
        return is_chord_light(adj)
    nb_masks = []
    for nb in neighbourhoods:
        mask = 0
        for v in nb:
            mask |= 1 << v
        nb_masks.append(mask)
    for s_mask in range(1 << core_size):
        t = s_mask.bit_count()
        if t < 4:
            continue
        contained = [i for i, m in enumerate(nb_masks) if m & ~s_mask == 0]
        if len(contained) < t:
            continue
        # Try every choice of t contained right vertices (small here).
        left = [v for v in range(core_size) if s_mask >> v & 1]
        for choice in itertools.combinations(contained, t):
            trial_nb = [neighbourhoods[i] for i in choice]
            # relabel left vertices to 0..t-1
            relabel = {v: i for i, v in enumerate(left)}
            trial_nb = [tuple(relabel[v] for v in nb) for nb in trial_nb]
            adj = join_core([0] * t, t, trial_nb)
            if hamiltonian_cycle(adj, (1 << (2 * t)) - 1) is not None:
                return False
    return True


def greedy_maximal(n, rng, order=None):
    """Random-order greedy maximal chord-light graph."""
    ps = pairs(n)
    if order is None:
        order = ps[:]
        rng.shuffle(order)
    edges = []
    for e in order:
        if is_chord_light(from_edges(n, edges + [e])):
            edges.append(e)
    return edges


def local_search(n, rng, restarts=20, swap_rounds=30):
    """Greedy + 1-for-2 swaps; returns best edge list found."""
    ps = pairs(n)
    best = []
    for _ in range(restarts):
        edges = set(greedy_maximal(n, rng))
        for _ in range(swap_rounds):
            improved = False
            for e in ps:
                if e not in edges and is_chord_light(from_edges(n, list(edges) + [e])):
                    edges.add(e)
                    improved = True
            # 1-for-2 swap
            elist = list(edges)
            rng.shuffle(elist)
            for r in elist:
                base = edges - {r}
                adds = []
                for e in ps:
                    if e not in base and is_chord_light(from_edges(n, list(base) + [e])):
                        adds.append(e)
                        if len(adds) >= 2:
                            break
                if len(adds) >= 2 and is_chord_light(
                    from_edges(n, list(base) + adds[:2])
                ):
                    edges = base | set(adds[:2])
                    improved = True
                    break
            if not improved:
                break
        if len(edges) > len(best):
            best = sorted(edges)
    return best


# --------------------------------------------------------------------------
# Sparse random graphs: peeling certificate + heuristic witness
# --------------------------------------------------------------------------


def peel_core(adj, min_deg=3):
    """Vertices surviving repeated deletion of vertices of degree
    ``< min_deg``.  A dense set W (e(W) >= 2|W|) contains a dense subset
    of minimum degree >= 3, so if the 3-core is empty the graph is
    certainly chord-light."""
    n = len(adj)
    alive = [True] * n
    deg = degrees(adj)
    queue = deque(v for v in range(n) if deg[v] < min_deg)
    while queue:
        v = queue.popleft()
        if not alive[v]:
            continue
        alive[v] = False
        for u in range(n):
            if alive[u] and (adj[v] >> u & 1):
                deg[u] -= 1
                if deg[u] < min_deg:
                    queue.append(u)
    return [v for v in range(n) if alive[v]]


def induced(adj, verts):
    idx = {v: i for i, v in enumerate(verts)}
    sub = [0] * len(verts)
    for v in verts:
        for u in verts:
            if adj[v] >> u & 1:
                sub[idx[v]] |= 1 << idx[u]
    return sub


def certify_random(adj, core_limit=18):
    """Returns 'light', 'bad', or 'undecided'.

    Exact when the 3-core is small enough for the subset oracle;
    otherwise searches for an explicit heavy cycle inside the core by
    trying Hamiltonian cycles of dense subsets of a greedy dense
    subgraph (witness only, never a false 'light').
    """
    core = peel_core(adj, 3)
    if not core:
        return "light"
    if len(core) <= core_limit:
        return "light" if is_chord_light(induced(adj, core)) else "bad"
    # Heuristic witness: take a maximal dense-ish subset by peeling to
    # min degree 4, then test Hamiltonian cycles on random subsets.
    core4 = peel_core(adj, 4)
    rng = random.Random(12345)
    pool = core4 if len(core4) >= 5 else core
    for _ in range(300):
        size = rng.randint(5, min(14, len(pool)))
        verts = rng.sample(pool, size)
        sub = induced(adj, verts)
        if edge_count(sub) >= 2 * size and hamiltonian_cycle(
            sub, (1 << size) - 1
        ):
            return "bad"
    return "undecided"


# --------------------------------------------------------------------------
# Paper parameters: Ackermann hierarchy and Proposition 5.1 constants
# --------------------------------------------------------------------------


def ackermann_thresholds():
    """The paper's F_0(k) = 2^(k^2), F_{i+1}(k) = F_i iterated k times,
    A(n) = max({1} u {k >= 2 : F_k(k) <= n}).

    Returns a dict of exact / logarithmic values showing A(n) = 1 for
    every remotely feasible n: already F_2(2) is a tower.
    """
    f0_2 = 2 ** 4
    f1_2_log2 = 16 * 16  # F_1(2) = F_0(F_0(2)) = F_0(16) = 2^256
    # F_2(2) = F_1(F_1(2)); log2 F_1(x) = (F_0(x))^2 = 2^(2x^2), so
    # log2 log2 F_2(2) = 2 * (F_1(2))^2 + 1 = 2^513 + 1.
    return {
        "F0(2)": f0_2,
        "log2 F1(2)": f1_2_log2,
        "log2 log2 F2(2)": 2 ** 513 + 1,
        "A(n)=1 for all n < F2(2)": True,
    }


def prop51_parameters(D=32):
    """Constants of Proposition 5.1 for k = 1..D.

    C_k = k^2+3k-3, tau_k = 1/2 + k/(4D), eta_k = k/(16D),
    K_k = 3(k^2-1), d_k = ceil(2 log2 k), a_k = a_{k-1} + 2 d_k + 2.
    """
    rows = []
    a = 0
    for k in range(1, D + 1):
        if k >= 2:
            d = math.ceil(2 * math.log2(k))
            a = a + 2 * d + 2
        else:
            d = 0
        rows.append(
            {
                "k": k,
                "C": k * k + 3 * k - 3,
                "tau": Fraction(1, 2) + Fraction(k, 4 * D),
                "eta": Fraction(k, 16 * D),
                "K": 3 * (k * k - 1),
                "d": d,
                "a": a,
            }
        )
    return rows


def min_path_cover(adj, mask):
    """Minimum path cover of the induced subgraph on ``mask`` (DP)."""
    verts = [v for v in range(len(adj)) if mask >> v & 1]
    length = len(verts)
    if length == 0:
        return 0
    idx = {v: i for i, v in enumerate(verts)}
    # dp[m] = bitmask of endpoints of a single path covering exactly m
    dp = [0] * (1 << length)
    for i in range(length):
        dp[1 << i] = 1 << i
    for m in range(1 << length):
        ends = dp[m]
        if not ends:
            continue
        for ei in range(length):
            if not (ends >> ei & 1):
                continue
            v = verts[ei]
            for w in verts:
                wi = idx[w]
                if not (m >> wi & 1) and (adj[v] >> w & 1):
                    dp[m | (1 << wi)] |= 1 << wi
    # cover[m] = min paths covering m
    cover = [length + 1] * (1 << length)
    cover[0] = 0
    for m in range(1 << length):
        if cover[m] > length:
            continue
        rest = ((1 << length) - 1) ^ m
        sub = rest
        while sub:
            if dp[sub]:
                nm = m | sub
                if cover[nm] > cover[m] + 1:
                    cover[nm] = cover[m] + 1
            sub = (sub - 1) & rest
    return cover[-1]


def sparsity_profile(adj):
    """For the paper's two sparsity conditions, compute exact profiles:

    - ``sigma(a)``: smallest sigma with e(W) <= (1+sigma)|W|-1 for all
      ``1 <= |W| <= a`` (as a Fraction, may be negative);
    - ``path_excess(tau, C)``: max over W of
      ``e(W) - (1+tau)|W| - C * p(W)`` where p(W) is the min path cover
      (<= 0 iff property P(tau, C) holds).
    """
    n = len(adj)
    counts = subset_edge_counts(adj)

    def sigma(a):
        worst = None
        for mask in range(1 << n):
            w = mask.bit_count()
            if 1 <= w <= a:
                val = Fraction(counts[mask] + 1 - w, w)
                if worst is None or val > worst:
                    worst = val
        return worst

    def path_excess(tau, C):
        worst = None
        for mask in range(1 << n):
            w = mask.bit_count()
            if w == 0:
                continue
            p = min_path_cover(adj, mask)
            val = counts[mask] - (1 + tau) * w - C * p
            if worst is None or val > worst:
                worst = val
        return worst

    return sigma, path_excess
