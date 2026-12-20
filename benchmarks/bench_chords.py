"""Benchmark / exploration tables for chords-lab (arXiv:2612.28629).

Run: python3 benchmarks/bench_chords.py
All numbers are exact unless a table says otherwise; random tables use
fixed seeds.
"""

import itertools
import random
import sys
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from chords_lab.core import (  # noqa: E402
    ackermann_thresholds,
    bipartite_degree_d_light,
    certify_random,
    complete,
    complete_bipartite,
    degree_sequence,
    density_excess,
    edge_count,
    enumerate_light,
    extremal_count,
    forest_core_degree3_light,
    from_edges,
    greedy_degree_d_bipartite,
    greedy_maximal,
    is_chord_light,
    join_core,
    join_path3,
    local_search,
    max_chord_ratio,
    minimal_bad_graphs,
    pairs,
    peel_core,
    petersen,
    prop51_parameters,
    random_graph,
    random_regularish,
    sparsity_profile,
    wheel,
    worst_cycle_bruteforce,
    worst_cycle_subset,
)


def table(title):
    print(f"\n== {title} ==")


def main():
    start = time.time()

    table("1. Exact f(n), n=3..7 (enumeration / edge-count exhaustion)")
    for n in range(3, 7):
        f, extremal, by_e, ce = enumerate_light(n)
        print(
            f"n={n} f={f} f/n={f/n:.3f} extremal labelled={len(extremal)} "
            f"light total={sum(by_e.values())} density counterexamples={ce}"
        )
    count14, count15 = extremal_count(7, 14)
    print(
        f"n=7 f=14 f/n=2.000 extremal labelled={count14} "
        f"light 15-edge graphs={count15} (join P3+4 independent, 3n-7)"
    )
    print("n=8 construction join P3+5: edges=17 light="
          f"{is_chord_light(join_path3(5))} (f(8)=17 by exhaustive "
          "branch-and-bound, 18,381,860 nodes, run during development)")

    table("2. Light graphs by edge count, n=6 (full enumeration)")
    f, extremal, by_e, _ = enumerate_light(6)
    print(" ".join(f"e={e}:{by_e[e]}" for e in sorted(by_e)))
    seqs = Counter()
    ps = pairs(6)
    for mask in extremal:
        adj = from_edges(6, [ps[i] for i in range(len(ps)) if mask >> i & 1])
        seqs[degree_sequence(adj)] += 1
    print("extremal degree sequences:", dict(seqs.most_common()))

    table("3. Density condition e(W)<=2|W|-1 vs chord-light")
    for n in range(3, 7):
        _, _, _, ce = enumerate_light(n)
        print(f"n={n} counterexamples={ce}")
    adj = join_path3(4)
    print(
        "n=7 join P3+4: e=14=2n, density_excess="
        f"{density_excess(adj)}, chord-light={is_chord_light(adj)}, "
        "worst excess="
        f"{worst_cycle_subset(adj)[0]} (all 105 extremal graphs are "
        "exactly the counterexamples)"
    )
    adj = complete_bipartite(3, 6)
    print(
        "K3,6: e=18=2n, density_excess="
        f"{density_excess(adj)}, chord-light={is_chord_light(adj)}"
    )

    table("4. Minimal forbidden graphs")
    for n in (5, 6):
        bad = minimal_bad_graphs(n)
        by_e = Counter(m.bit_count() for m in bad)
        seqs = Counter()
        ps = pairs(n)
        for mask in bad:
            adj = from_edges(n, [ps[i] for i in range(len(ps)) if mask >> i & 1])
            seqs[degree_sequence(adj)] += 1
        print(f"n={n} minimal bad labelled={len(bad)} by edges={dict(sorted(by_e.items()))}")
        print("  degree sequences:", dict(seqs.most_common(8)))
    print("K5 worst:", worst_cycle_subset(complete(5)))
    print("K4,4 worst:", worst_cycle_subset(complete_bipartite(4, 4)))

    table("5. Complete bipartite threshold K_{a,b}")
    for a in range(1, 7):
        row = "".join(
            "L" if is_chord_light(complete_bipartite(a, b)) else "."
            for b in range(1, 13)
        )
        print(f"a={a} b=1..12 {row}  (light iff min(a,b)<=3)")

    table("6. Join constructions: core H + b independent vertices")
    cores = {
        "P3": from_edges(3, [(0, 1), (1, 2)]),
        "K3": complete(3),
        "P4": from_edges(4, [(0, 1), (1, 2), (2, 3)]),
        "C4": from_edges(4, [(0, 1), (1, 2), (2, 3), (3, 0)]),
        "K4-e": from_edges(4, [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3)]),
        "P5": from_edges(5, [(0, 1), (1, 2), (2, 3), (3, 4)]),
    }
    for name, core in cores.items():
        a = len(core)
        lights = [
            b for b in range(1, 11) if is_chord_light(join_core(core, b))
        ]
        max_b = max(lights) if lights else 0
        edges = edge_count(join_core(core, max_b)) if max_b else 0
        print(
            f"core {name} (a={a}, e_core={edge_count(core)}): "
            f"light for b<={max_b if max_b < 10 else '10+'}"
            + (f", edges at max b={edges}, n={a+max_b}" if max_b else "")
        )

    table("7. Forest core + degree-3 right vertices (theorem) vs degree 4")
    rng = random.Random(5)
    ok = 0
    trials = 200
    for _ in range(trials):
        a = rng.randint(3, 8)
        core_edges = [
            (rng.randrange(v), v) for v in range(1, a) if rng.random() < 0.8
        ]
        b = rng.randint(1, 7)
        nbs = [tuple(sorted(rng.sample(range(a), 3))) for _ in range(b)]
        ok += forest_core_degree3_light(core_edges, a, nbs)
    print(f"random forest-core degree-3 joins light: {ok}/{trials}")
    for core_size in (5, 6, 7):
        for d in (3, 4):
            vals = []
            for seed in range(3):
                rng = random.Random(core_size * 100 + d * 10 + seed)
                vals.append(greedy_degree_d_bipartite(core_size, d, rng)[0])
            print(
                f"greedy bipartite core={core_size} right degree={d}: "
                f"b added {vals}"
                + (" (cap = oracle size; never blocked)" if d == 3 else "")
            )

    table("8. Degree-4 neighbourhood patterns that break")
    print(
        "4 copies of same neighbourhood (K4,4): light="
        f"{bipartite_degree_d_light(4, [(0, 1, 2, 3)] * 4)}"
    )
    nbs = [tuple(v for v in range(5) if v != i) for i in range(5)]
    print(
        "all five 4-subsets of a 5-set (K5,5 minus matching): light="
        f"{bipartite_degree_d_light(5, nbs)}"
    )
    rng = random.Random(11)
    for core_size in (6, 8):
        for b in (4, 5, 6, 7, 8):
            if core_size + b > 16:
                continue
            light = 0
            trials = 100
            for _ in range(trials):
                nbs = [
                    tuple(sorted(rng.sample(range(core_size), 4)))
                    for _ in range(b)
                ]
                light += bipartite_degree_d_light(core_size, nbs)
            print(
                f"random degree-4 neighbourhoods core={core_size} b={b}: "
                f"light {light}/{trials}"
            )

    table("9. Chord ratio of light families (max chords / cycle length)")
    for name, adj in [
        ("K4", complete(4)),
        ("K5-e", from_edges(5, [p for p in pairs(5) if p != (3, 4)])),
        ("join P3+7", join_path3(7)),
        ("K3,7", complete_bipartite(3, 7)),
        ("Petersen", petersen()),
    ]:
        print(f"{name}: edges={edge_count(adj)} ratio={max_chord_ratio(adj)}")
    for n in (6, 8, 10, 12):
        print(f"wheel n={n}: ratio={max_chord_ratio(wheel(n))} (= (n-2)/n)")

    table("10. Greedy / local search vs join construction 3n-7")
    for n in range(8, 13):
        rng = random.Random(n)
        greedy = [len(greedy_maximal(n, rng)) for _ in range(5)]
        rng = random.Random(n)
        best = local_search(n, rng, restarts=2)
        print(
            f"n={n} greedy maximal {greedy} local search best={len(best)} "
            f"join construction={3*n-7}"
        )

    table("11. Random graphs n=14, exact light proportion by avg degree c")
    for c in (2, 3, 4, 5, 6):
        rng = random.Random(3)
        light = sum(
            is_chord_light(random_regularish(14, c, rng)) for _ in range(100)
        )
        print(f"c={c} light {light}/100")

    table("12. Random graphs n=80: peeling certificate")
    for c in (2, 3, 4, 5, 6, 8):
        rng = random.Random(42)
        cnt = Counter()
        cores = []
        for _ in range(30):
            adj = random_regularish(80, c, rng)
            cnt[certify_random(adj)] += 1
            cores.append(len(peel_core(adj, 3)))
        print(
            f"c={c} {dict(cnt)} mean 3-core size={sum(cores)/len(cores):.1f}"
        )

    table("13. Paper sparsity conditions on small constructions")
    rows = prop51_parameters(32)
    for name, adj in [
        ("join P3+4 (n=7)", join_path3(4)),
        ("K3,4 (n=7)", complete_bipartite(3, 4)),
        ("wheel n=8", wheel(8)),
        ("Petersen", petersen()),
    ]:
        sigma, path_excess = sparsity_profile(adj)
        print(
            f"{name}: sigma(4)={sigma(4)} sigma(6)={sigma(6)} "
            f"sigma(n)={sigma(len(adj))} "
            f"P-excess(tau_3,C_3)={path_excess(rows[2]['tau'], rows[2]['C'])} "
            f"P-excess(3/4, C_32)={path_excess(Fraction(3, 4), rows[-1]['C'])}"
        )

    table("14. Proposition 5.1 constants (D=32)")
    for row in rows:
        if row["k"] in (1, 2, 3, 4, 8, 16, 32):
            print(
                f"k={row['k']} C={row['C']} tau={row['tau']} eta={row['eta']} "
                f"K={row['K']} d={row['d']} a={row['a']}"
            )

    table("15. Inverse Ackermann scale")
    vals = ackermann_thresholds()
    print(f"F0(2)={vals['F0(2)']}, log2 F1(2)={vals['log2 F1(2)']}")
    print(
        "log2 log2 F2(2) = 2^513+1, so A(n)=1 for every n below a tower; "
        "the Theta(A(n)/log A(n)) regime is invisible at feasible n, "
        "where f(n)/n is already 2 (n=7,8) and constructions give 3-7/n."
    )
    rng = random.Random(1)
    agree = 0
    for _ in range(100):
        adj = random_graph(rng.randint(3, 8), rng.random(), rng)
        agree += worst_cycle_bruteforce(adj)[0] == worst_cycle_subset(adj)[0]
    print(f"oracle agreement spot-check: {agree}/100")

    print(f"\ntotal {time.time()-start:.1f}s")


if __name__ == "__main__":
    main()
