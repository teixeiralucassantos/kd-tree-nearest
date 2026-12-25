import random

import pytest

from kd_tree_nearest import KDTree


def _brute_force_nearest(points, query):
    return min(points, key=lambda p: sum((a - b) ** 2 for a, b in zip(p, query)))


def _brute_force_k_nearest(points, query, k):
    return sorted(points, key=lambda p: sum((a - b) ** 2 for a, b in zip(p, query)))[:k]


class TestKDTree:
    def test_nearest_matches_brute_force_for_a_small_hand_built_example(self):
        points = [(2, 3), (5, 4), (9, 6), (4, 7), (8, 1), (7, 2)]
        tree = KDTree(points)
        query = (9, 2)
        assert tree.nearest(query) == _brute_force_nearest(points, query)

    def test_nearest_matches_brute_force_distance_over_many_random_2d_cases(self):
        """The strongest available correctness check: the k-d
        tree's nearest-neighbor result is compared against an
        independent, trivially-correct brute-force linear scan
        across many random point sets and query points."""
        rng = random.Random(17)
        for _ in range(30):
            n = rng.randint(1, 100)
            points = [(rng.uniform(0, 100), rng.uniform(0, 100)) for _ in range(n)]
            tree = KDTree(points)
            for _ in range(10):
                query = (rng.uniform(0, 100), rng.uniform(0, 100))
                expected = _brute_force_nearest(points, query)
                actual = tree.nearest(query)
                expected_dist = sum((a - b) ** 2 for a, b in zip(expected, query))
                actual_dist = sum((a - b) ** 2 for a, b in zip(actual, query))
                assert abs(expected_dist - actual_dist) < 1e-9

    def test_k_nearest_matches_brute_force_over_many_random_3d_cases(self):
        rng = random.Random(17)
        for _ in range(20):
            n = rng.randint(5, 80)
            points = [
                (rng.uniform(0, 50), rng.uniform(0, 50), rng.uniform(0, 50))
                for _ in range(n)
            ]
            tree = KDTree(points)
            k = rng.randint(1, n)
            query = (rng.uniform(0, 50), rng.uniform(0, 50), rng.uniform(0, 50))

            expected = _brute_force_k_nearest(points, query, k)
            actual = tree.k_nearest(query, k)
            assert len(actual) == k

            expected_dists = sorted(sum((a - b) ** 2 for a, b in zip(p, query)) for p in expected)
            actual_dists = sorted(sum((a - b) ** 2 for a, b in zip(p, query)) for p in actual)
            assert all(abs(e - a) < 1e-9 for e, a in zip(expected_dists, actual_dists))

    def test_single_point_tree_returns_that_point(self):
        tree = KDTree([(1, 1)])
        assert tree.nearest((5, 5)) == (1, 1)

    def test_querying_an_empty_tree_raises_value_error(self):
        with pytest.raises(ValueError):
            KDTree([]).nearest((0, 0))
