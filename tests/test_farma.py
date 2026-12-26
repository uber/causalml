"""Analytic and numerical checks for the FARMA point estimator."""

import unittest

import numpy as np

from causalml.inference.mediation import _project, estimate_farma


def fit(data, seed=0, k=1, r=1, batch=None):
    X, y, a, M = data
    return estimate_farma(
        X,
        y,
        treatment=a,
        mediator=M,
        rank_x=k,
        rank_m=r,
        random_state=seed,
        batch_size=batch,
    )


def balanced(seed=23, shift=2.0):
    # A full factorial design in each regression fold. All structural errors
    # have mean zero conditional on baseline and treatment in this fixture.
    n = 32
    idx = np.random.default_rng(seed).permutation(n)
    x, a, u = np.empty((3, n))
    x[idx] = np.tile([-1.0, -1, 1, 1], 8)
    a[idx] = np.tile([0.0] * 8 + [1.0] * 8, 2)
    u[idx] = np.tile([-1.0, 1], 16)
    m = 1.0 + 0.4 * x + shift * a + u
    y = x + 3 * a + (1 + a) * m
    X = np.outer(x, np.linspace(-2, 2, 64))
    M = np.outer(m, np.linspace(0.1, 2, 96))
    return X, y, a, M


class TestFarma(unittest.TestCase):
    def test_exact_interaction_with_nonzero_control_intercept(self):
        s = fit(balanced(), seed=23)
        np.testing.assert_allclose([s.theta00, s.theta10, s.theta11], [1, 5, 9])
        np.testing.assert_allclose([s.nde, s.nie, s.te], [4, 4, 8])

    def test_zero_indirect_path_despite_interaction(self):
        s = fit(balanced(shift=0.0), seed=23)
        np.testing.assert_allclose([s.nde, s.nie, s.te], [4, 0, 4], atol=1e-12)

    def test_nonzero_baseline_with_treatment_interaction(self):
        # In split order, each pair has opposite mediator errors. The extra
        # row has zero error. The two folds and treatment arms have different
        # baseline means, while the mean over all 17 rows is 4.
        a = np.r_[0, np.tile(np.repeat([0, 1], 4), 2)]
        x = np.r_[4, np.repeat([1, 3, 3, 5, 3, 5, 5, 7], 2)]
        m = 1 + x + 2 * a + np.r_[0, np.tile([-1, 1], 8)]
        y = x + 3 * a + a * x + (1 + a) * m
        order = np.argsort(np.random.default_rng(23).permutation(len(a)))
        data = x[order, None], y[order], a[order], m[order, None]

        # The conditional means are 1 + 2x, 5 + 4x and 9 + 4x.
        for batch in (None, 3):
            with self.subTest(batch=batch):
                s = fit(data, seed=23, batch=batch)
                np.testing.assert_allclose(
                    [s.theta00, s.theta10, s.theta11], [9, 21, 25]
                )
                np.testing.assert_allclose([s.nde, s.nie, s.te], [12, 4, 16])

    def test_batched_keeps_weak_independent_direction(self):
        X, y, a, M = balanced()
        # The second singular value is resolvable by SVD, but its square
        # is below the roundoff level of the scatter matrix.
        weak = np.empty(len(a))
        weak[np.random.default_rng(23).permutation(len(a))] = np.tile([-1, 1, 1, -1], 8)
        X = np.column_stack((X[:, 0], X[:, 0] + 1e-9 * weak))
        for batch in (None, 1, 7, 64):
            with self.subTest(batch=batch):
                s = fit((X, y, a, M), seed=23, k=2, batch=batch)
                np.testing.assert_allclose([s.theta00, s.theta10, s.theta11], [1, 5, 9])

    def test_batched_matches_svd_with_noisy_proxies(self):
        rng = np.random.default_rng(121)
        a = rng.integers(0, 2, size=301)
        X = rng.normal(size=(len(a), 5))
        M = rng.normal(size=(len(a), 9)) + a[:, None]
        y = X[:, 0] + 0.2 * a + (0.3 + 0.5 * a) * M[:, 1]
        data = (X, y, a, M)
        expected = fit(data, k=3, r=2)
        for size in (1, 17, 1024):
            actual = fit(data, k=3, r=2, batch=size)
            np.testing.assert_allclose(
                [actual.theta00, actual.theta10, actual.theta11],
                [expected.theta00, expected.theta10, expected.theta11],
                rtol=0,
                atol=1e-10,
            )

    def test_two_factors_per_panel_with_rotation_and_negative_direct_effect(self):
        rng = np.random.default_rng(8)
        x = rng.normal(size=(120, 2))
        a = rng.integers(0, 2, 120)
        m = np.empty_like(x)
        for fold in np.array_split(np.random.default_rng(17).permutation(120), 2):
            for arm in (0, 1):
                rows = fold[a[fold] == arm]
                design = np.column_stack([np.ones(len(rows)), x[rows]])
                u = rng.normal(size=(len(rows), 2))
                u -= design @ np.linalg.lstsq(design, u, rcond=None)[0]
                m[rows] = x[rows] + [arm, 2 * arm] + u
        y = -2 * a + x[:, 0] + m[:, 0] + a * (m[:, 0] + m[:, 1])
        X = x @ rng.normal(size=(2, 140))
        M = m @ rng.normal(size=(2, 180))
        s = fit((X, y, a, M), seed=17, k=2, r=2)
        # At baseline x the direct effect is -2 + x[0] + x[1].
        nde = -2 + x.sum(axis=1).mean()
        np.testing.assert_allclose([s.nde, s.nie, s.te], [nde, 4, nde + 4], atol=1e-11)

    def test_projection_center_and_basis_exclude_regression_rows(self):
        panel = np.array([[1.0, 0.0], [3.0, 0.0], [2.0, 0.0], [3.0, 1e6], [5.0, -1e6]])
        for batch in (None, 2):
            with self.subTest(batch=batch):
                scores = _project(panel, np.arange(3), np.arange(3, 5), 1, "X", batch)
                np.testing.assert_allclose(
                    abs(scores[:, 0]), np.array([1, 3]) / np.sqrt(2)
                )

    def test_repeatable_without_modifying_inputs(self):
        data = balanced()
        before = [z.copy() for z in data]
        s = fit(data, seed=23)
        self.assertEqual(s, fit(data, seed=23))
        self.assertAlmostEqual(s.te, s.nde + s.nie)
        for original, current in zip(before, data):
            np.testing.assert_array_equal(original, current)

    def test_reject_invalid_inputs(self):
        X, y, a, M = balanced()
        for data in (
            (X[:-1], y, a, M),
            (X, y[:, None], a, M),
            (X, y, a + 1, M),
            (X, y, a, M * np.nan),
            (X, y, np.zeros_like(a), M),
        ):
            with self.assertRaises(ValueError):
                fit(data)
        for invalid in (0, -2, 1.5, True, 33):
            with self.assertRaises(ValueError):
                fit((X, y, a, M), k=invalid)

    def test_reject_unavailable_training_rank(self):
        for batch in (None, 7):
            with self.assertRaisesRegex(ValueError, "numerical rank"):
                fit(balanced(), seed=23, k=2, batch=batch)

    def test_rank_cutoff_uses_original_training_size(self):
        # The singular value ratio is above 2 * eps but below 64 * eps.
        # Reducing the training matrix to a 2x2 R must not change the cutoff.
        block = [[1.0, 0.0], [-1.0, 0.0], [0.0, 1e-15], [0.0, -1e-15]]
        panel = np.tile(block, (17, 1))
        for batch in (None, 7):
            with self.assertRaisesRegex(ValueError, "numerical rank"):
                _project(panel, np.arange(64), np.arange(64, 68), 2, "X", batch)

    def test_bad_batch_size_or_seed(self):
        for bad in (False, 0, 1.5, -1):
            with self.assertRaises(ValueError):
                fit(balanced(), seed=23, batch=bad)
        for bad in (True, -1, 2.5):
            with self.assertRaises(ValueError):
                fit(balanced(), seed=bad)

    def test_reject_collinear_outcome_design(self):
        X, y, a, _ = balanced()
        with self.assertRaisesRegex(ValueError, "Rank-deficient"):
            fit((X, y, a, X), seed=23)

    def test_reject_tiny_arm(self):
        X, y, a, M = balanced()
        a[:] = 0
        a[0] = 1
        with self.assertRaisesRegex(ValueError, "Too few"):
            fit((X, y, a, M))
