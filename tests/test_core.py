import itertools
import random
import unittest
from fractions import Fraction

from chords_lab.core import (
    ackermann_thresholds,
    bipartite_degree_d_light,
    certify_random,
    complete,
    complete_bipartite,
    cycle_chords,
    degree_sequence,
    density_excess,
    edge_count,
    enumerate_light,
    extremal_count,
    forest_core_degree3_light,
    from_edges,
    greedy_degree_d_bipartite,
    hamiltonian_cycle,
    induced,
    is_chord_light,
    is_cycle,
    join_core,
    join_path3,
    max_chord_ratio,
    min_path_cover,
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


class TestOracles(unittest.TestCase):
    def test_oracle_agreement_random(self):
        rng = random.Random(1)
        for _ in range(200):
            n = rng.randint(3, 8)
            adj = random_graph(n, rng.random(), rng)
            a = worst_cycle_bruteforce(adj)
            b = worst_cycle_subset(adj)
            self.assertEqual(a[0], b[0])
            if b[1] is not None:
                self.assertTrue(is_cycle(adj, b[1]))
                self.assertEqual(cycle_chords(adj, b[1]), b[2])

    def test_minimal_forbidden(self):
        # K5: Hamiltonian cycle has 5 chords = 5 vertices.
        excess, cyc, chords = worst_cycle_subset(complete(5))
        self.assertEqual((excess, chords), (0, 5))
        # K4,4: Hamiltonian cycle has 8 chords (paper, Lemma 3.3 proof).
        excess, cyc, chords = worst_cycle_subset(complete_bipartite(4, 4))
        self.assertEqual((excess, chords), (0, 8))
        # Removing any edge from either makes it chord-light.
        for adj in (complete(5), complete_bipartite(4, 4)):
            n = len(adj)
            for e in pairs(n):
                if adj[e[0]] >> e[1] & 1:
                    sub = from_edges(
                        n,
                        [
                            p
                            for p in pairs(n)
                            if p != e and (adj[p[0]] >> p[1] & 1)
                        ],
                    )
                    self.assertTrue(is_chord_light(sub))

    def test_bipartite_threshold(self):
        for a in range(1, 8):
            for b in range(1, 11):
                self.assertEqual(
                    is_chord_light(complete_bipartite(a, b)),
                    min(a, b) <= 3,
                    (a, b),
                )


class TestExactExtremal(unittest.TestCase):
    def test_f_small(self):
        expected = {3: 3, 4: 6, 5: 9, 6: 11}
        for n, f in expected.items():
            got, extremal, _, counterexamples = enumerate_light(n)
            self.assertEqual(got, f)
            self.assertEqual(counterexamples, 0)
        # n=5 extremal graphs are exactly K5 minus an edge: 10 labelled.
        _, extremal, _, _ = enumerate_light(5)
        self.assertEqual(len(extremal), 10)

    def test_f7(self):
        # 14-edge construction exists; no 15-edge graph is chord-light;
        # exactly 105 labelled extremal graphs, all join P3 + 4 independent.
        self.assertTrue(is_chord_light(join_path3(4)))
        self.assertEqual(edge_count(join_path3(4)), 14)
        count14, count15 = extremal_count(7, 14)
        self.assertEqual(count14, 105)
        self.assertEqual(count15, 0)

    def test_extremal7_structure(self):
        ps = pairs(7)
        seen = 0
        for combo in itertools.combinations(range(len(ps)), 14):
            mask = sum(1 << i for i in combo)
            adj = from_edges(7, [ps[i] for i in combo])
            if is_chord_light(adj):
                seen += 1
                self.assertEqual(degree_sequence(adj), (6, 5, 5, 3, 3, 3, 3))
                # The whole vertex set is dense: e = 2n, yet chord-light.
                self.assertEqual(density_excess(adj), 0)
        self.assertEqual(seen, 105)

    def test_minimal_bad_small(self):
        # On 5 vertices the unique (labelled: 1) minimal bad graph is K5.
        bad5 = minimal_bad_graphs(5)
        self.assertEqual(len(bad5), 1)
        self.assertEqual(bad5[0].bit_count(), 10)


class TestConstructions(unittest.TestCase):
    def test_join_path3_always_light(self):
        for b in range(1, 13):
            adj = join_path3(b)
            self.assertEqual(edge_count(adj), 3 * b + 2)
            self.assertTrue(is_chord_light(adj))
            self.assertEqual(worst_cycle_subset(adj)[0], -1 if b >= 3 else b - 4)

    def test_join_triangle_breaks_at_3(self):
        core = complete(3)
        for b in range(1, 7):
            self.assertEqual(is_chord_light(join_core(core, b)), b < 3)

    def test_forest_core_degree3_theorem(self):
        rng = random.Random(5)
        for _ in range(60):
            a = rng.randint(3, 7)
            # random forest core
            core_edges = []
            for v in range(1, a):
                if rng.random() < 0.8:
                    core_edges.append((rng.randrange(v), v))
            b = rng.randint(1, 6)
            neighbourhoods = [
                tuple(sorted(rng.sample(range(a), min(3, a)))) for _ in range(b)
            ]
            self.assertTrue(
                forest_core_degree3_light(core_edges, a, neighbourhoods)
            )

    def test_degree4_bipartite_checker(self):
        rng = random.Random(7)
        for _ in range(120):
            core = rng.randint(4, 7)
            b = rng.randint(1, 7)
            nbs = [tuple(sorted(rng.sample(range(core), 4))) for _ in range(b)]
            adj = join_core([0] * core, b, nbs)
            self.assertEqual(
                bipartite_degree_d_light(core, nbs), is_chord_light(adj)
            )
        # Four right vertices with the same neighbourhood = K4,4.
        self.assertFalse(bipartite_degree_d_light(4, [(0, 1, 2, 3)] * 4))
        # All five 4-subsets of a 5-set: K5,5 minus a matching is bad.
        nbs = [tuple(v for v in range(5) if v != i) for i in range(5)]
        self.assertFalse(bipartite_degree_d_light(5, nbs))

    def test_greedy_degree4_stops(self):
        rng = random.Random(60)
        b, _ = greedy_degree_d_bipartite(6, 4, rng)
        self.assertLessEqual(b, 5)
        rng = random.Random(63)
        b3, _ = greedy_degree_d_bipartite(6, 3, rng)
        self.assertEqual(b3, 10)  # capped by exact-oracle size, never blocked

    def test_wheel_ratio(self):
        for n in range(5, 11):
            adj = wheel(n)
            self.assertTrue(is_chord_light(adj))
            self.assertEqual(max_chord_ratio(adj), Fraction(n - 2, n))

    def test_petersen_light(self):
        self.assertTrue(is_chord_light(petersen()))


class TestPaperParameters(unittest.TestCase):
    def test_ackermann(self):
        vals = ackermann_thresholds()
        self.assertEqual(vals["F0(2)"], 16)
        self.assertEqual(vals["log2 F1(2)"], 256)
        self.assertEqual(vals["log2 log2 F2(2)"], 2**513 + 1)

    def test_prop51(self):
        rows = prop51_parameters(32)
        self.assertEqual(rows[0]["C"], 1)
        self.assertEqual(rows[-1]["tau"], Fraction(3, 4))
        self.assertEqual(rows[-1]["eta"], Fraction(1, 16))
        self.assertEqual(rows[1]["K"], 9)
        # a_k = O(k log k): a_32 is small compared with D.
        self.assertEqual(rows[-1]["a"], 558)

    def test_sparsity_profile_join(self):
        adj = join_path3(4)
        sigma, path_excess = sparsity_profile(adj)
        # Local sparsity with sigma < 1 fails already at |W| = 6
        # (core + 3 independent vertices: e = 11 > 2*6-1).
        self.assertGreaterEqual(sigma(6), 1)
        # But P(tau, C) with the paper's k=3, D=32 constants holds here.
        rows = prop51_parameters(32)
        self.assertLessEqual(path_excess(rows[2]["tau"], rows[2]["C"]), 0)

    def test_min_path_cover(self):
        self.assertEqual(min_path_cover(complete(3), 0b111), 1)
        self.assertEqual(min_path_cover(from_edges(4, []), 0b1111), 4)
        self.assertEqual(min_path_cover(petersen(), (1 << 10) - 1), 1)


class TestRandom(unittest.TestCase):
    def test_peeling_certificate(self):
        rng = random.Random(42)
        # Average degree 2: 3-core empty, certified light.
        for _ in range(10):
            adj = random_regularish(80, 2, rng)
            self.assertEqual(certify_random(adj), "light")
        # A planted K5 is certified bad.
        adj = random_regularish(30, 2, rng)
        for a, b in pairs(5):
            adj[a] |= 1 << b
            adj[b] |= 1 << a
        self.assertEqual(certify_random(adj), "bad")

    def test_hamiltonian_dp(self):
        adj = complete_bipartite(3, 4)
        self.assertIsNone(hamiltonian_cycle(adj, (1 << 7) - 1))
        adj = complete_bipartite(3, 3)
        cyc = hamiltonian_cycle(adj, (1 << 6) - 1)
        self.assertTrue(is_cycle(adj, cyc))
        sub = induced(petersen(), list(range(10)))
        self.assertIsNone(hamiltonian_cycle(sub, (1 << 10) - 1))


if __name__ == "__main__":
    unittest.main()
