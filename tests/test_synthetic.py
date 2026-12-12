"""Check the synthetic instance generator in experiments/pipelines/synthetic.py."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from experiments.pipelines.paths import COURSE
from experiments.pipelines.synthetic import (
    DELTA_PER_R, FAMILIES, generate, mirror_across_anchor_line, place_holes, position_error, to_instance, twin,
    u_region,
)

sys.path.insert(0, str(COURSE))
import problem


def true_lengths(made):
    x, edges = made.arrays["x_true"], made.arrays["edges"]
    return np.linalg.norm(x[edges[:, 0]] - x[edges[:, 1]], axis=1)


class SyntheticTests(unittest.TestCase):
    def test_same_seed_gives_the_same_instance(self):
        first, second = generate("D", 300, seed=3), generate("D", 300, seed=3)
        for key in first.arrays:
            np.testing.assert_array_equal(first.arrays[key], second.arrays[key])
        self.assertEqual(first.meta, second.meta)
        self.assertFalse(np.array_equal(first.arrays["x_true"], generate("D", 300, seed=4).arrays["x_true"]))

    def test_course_format_and_constraints(self):
        for family in FAMILIES:
            with self.subTest(family=family):
                made = generate(family, 400, seed=1)
                param = to_instance(made)
                n = param.n
                self.assertEqual((param.n, param.q, param.kind), (400, 2, family))
                self.assertEqual(param.x0.shape, (n, 2))
                self.assertEqual(param.x_true.shape, (n, 2))
                self.assertEqual(len(param.anchor), FAMILIES[family].n_anchors)
                self.assertEqual(len(np.unique(param.anchor)), len(param.anchor))
                np.testing.assert_array_equal(param.anchor_pos, param.x_true[param.anchor])
                np.testing.assert_array_equal(param.x0[param.anchor], param.anchor_pos)
                self.assertEqual(param.violation(param.x_true), 0.0)
                self.assertTrue(np.all(param.dist >= 0))
                self.assertTrue(np.all(param.edges[:, 0] < param.edges[:, 1]))

    def test_disk_graph_has_every_close_pair(self):
        made = generate("D", 250, seed=2)
        radius = made.settings["radius"]
        x = made.arrays["x_true"]
        gaps = np.linalg.norm(x[:, None] - x[None], axis=2)
        i, j = np.nonzero(np.triu(gaps < radius, k=1))
        expected = {(a, b) for a, b in zip(i.tolist(), j.tolist())}
        self.assertEqual({tuple(e) for e in made.arrays["edges"].tolist()}, expected)

    def test_degree_connectivity_and_target(self):
        made = generate("C", 1500, seed=0, degree=14.0)
        param = to_instance(made)
        degree = np.bincount(param.edges.ravel(), minlength=param.n)
        self.assertGreaterEqual(degree[param.free].min(), 3)
        graph = coo_matrix((np.ones(len(param.edges)), tuple(param.edges.T)), shape=(param.n, param.n))
        self.assertEqual(connected_components(graph, directed=False)[0], 1)
        self.assertAlmostEqual(degree.mean(), 14.0, delta=0.5)

    def test_measurements_follow_the_model(self):
        made = generate("D", 1500, seed=5)
        radius, wrong = made.settings["radius"], made.arrays["wrong"]
        dist, length = made.arrays["dist"], true_lengths(made)
        self.assertAlmostEqual(wrong.mean(), 0.40, delta=0.03)
        self.assertTrue(np.all(dist[wrong] <= 2 * radius))
        relative = (dist[~wrong] - length[~wrong]) / length[~wrong]
        self.assertAlmostEqual(relative.std(), 0.03, delta=0.005)                    # multiplicative 3%
        self.assertAlmostEqual(made.meta["delta"], DELTA_PER_R * radius)
        additive = generate("D", 1500, seed=5, noise_kind="additive")
        a_wrong = additive.arrays["wrong"]
        error = additive.arrays["dist"][~a_wrong] - true_lengths(additive)[~a_wrong]
        self.assertAlmostEqual(error.std() / additive.settings["radius"], 0.03, delta=0.005)

    def test_squared_family_has_no_wrong_distances(self):
        made = generate("A", 64, seed=0)
        self.assertFalse(made.arrays["wrong"].any())
        self.assertEqual((made.meta["loss"], made.meta["delta"]), ("squared", 0.0))

    def test_regions_keep_nodes_out_of_holes(self):
        x = generate("C", 800, seed=0).arrays["x_true"]
        self.assertTrue(u_region(x).all())
        strip = generate("B", 800, seed=0).arrays["x_true"]
        self.assertTrue(np.all(np.abs(strip[:, 1] - 0.5) < 0.05))
        made = generate("H", 2000, seed=0, holes=5)
        centers, radius = np.array(made.settings["hole_centers"]), made.settings["hole_radius"]
        gaps = np.linalg.norm(made.arrays["x_true"][:, None] - centers[None], axis=2)
        self.assertTrue(np.all(gaps > radius))

    def test_holes_do_not_overlap(self):
        for count in (1, 3, 5):
            centers, radius = place_holes(count, 0.2, np.random.default_rng(count))
            self.assertEqual(len(centers), count)
            self.assertAlmostEqual(count * np.pi * radius ** 2, 0.2)
            for a in range(count):
                for b in range(a):
                    self.assertGreater(np.linalg.norm(centers[a] - centers[b]), 2 * radius)

    def test_twin_matches_public_size_and_degree(self):
        public = problem.load(COURSE / "public" / "B_1.npz")
        param = to_instance(twin(public, 0))
        self.assertEqual((param.kind, param.n), ("B", public.n))
        self.assertAlmostEqual(len(param.edges) / len(public.edges), 1.0, delta=0.05)

    def test_position_error_forgives_the_mirror_image_only_for_collinear_anchors(self):
        strip = to_instance(generate("B", 400, seed=0))
        radius = strip.meta["synthetic"]["radius"]
        mirrored = mirror_across_anchor_line(strip.x_true, strip.anchor_pos)
        self.assertGreater(np.abs(mirrored - strip.x_true).max(), 0.01)
        np.testing.assert_allclose(mirrored[strip.anchor], strip.anchor_pos, atol=0.05)   # anchors near the line
        self.assertEqual(position_error(strip, strip.x_true, radius), (0.0, 0.0, False))
        rmse, off, flag = position_error(strip, mirrored, radius)
        self.assertTrue(flag)
        self.assertAlmostEqual(rmse, 0.0, places=9)
        square = to_instance(generate("D", 400, seed=0))
        moved = square.x_true + np.array([2 * square.meta["synthetic"]["radius"], 0.0])
        rmse, off, flag = position_error(square, moved, square.meta["synthetic"]["radius"])
        self.assertEqual((round(rmse, 9), off, flag), (2.0, 1.0, False))

    def test_saved_file_loads_with_the_course_loader(self):
        made = generate("B", 300, seed=1)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "B.npz"
            made.save(path)
            param = problem.load(path)
        np.testing.assert_array_equal(param.x_true, made.arrays["x_true"])
        self.assertAlmostEqual(param.objective(param.x_true), to_instance(made).objective(made.arrays["x_true"]))


if __name__ == "__main__":
    unittest.main()
