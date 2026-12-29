"""Analytic and numerical checks for the FARMA point estimator."""

import unittest
import warnings

import numpy as np

from causalml.inference.mediation import MediationEffects, _project, estimate_farma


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


def factor_panel(n, width, rank, noise=1.0, seed=0):
    rng = np.random.default_rng(seed)
    signal = rng.normal(size=(n, rank)) @ rng.normal(size=(rank, width))
    return signal + noise * rng.normal(size=(n, width))


def selected(panel, batch=None, limit=100, n_train=None):
    train = np.arange(n_train or len(panel))
    return _project(panel, train, train[:1], None, "X", batch, limit).shape[1]


def assert_same_fit(actual, expected):
    np.testing.assert_equal(
        (actual.rank_x, actual.rank_m), (expected.rank_x, expected.rank_m)
    )
    np.testing.assert_allclose(
        [actual.theta00, actual.theta10, actual.theta11],
        [expected.theta00, expected.theta10, expected.theta11],
        atol=1e-9,
    )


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
        X, y, a, M = balanced()
        # The second panel varies by little more than the roundoff of its mean.
        flat = 1e17 + 30 * np.random.default_rng(0).normal(size=(len(a), 3))
        for X, rank in ((X, 2), (flat, None)):
            for batch in (None, 7):
                with self.subTest(rank=rank, batch=batch):
                    with self.assertRaisesRegex(ValueError, "numerical rank"):
                        fit((X, y, a, M), seed=23, k=rank, batch=batch)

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
        for rank in (1, None):
            with self.assertRaisesRegex(ValueError, "Too few"):
                fit((X, y, a, M), k=rank, r=rank)

    def test_selected_ranks_reproduce_the_explicit_fit(self):
        X, M = factor_panel(300, 60, 2), factor_panel(300, 45, 3, seed=1)
        a = np.tile([0, 1], 150)
        data = X, X[:, 0] + a + M[:, 0], a, M
        for batch in (None, 40):
            with self.subTest(batch=batch):
                s = fit(data, k=None, r=None, batch=batch)
                self.assertEqual((s.rank_x, s.rank_m), ((2, 2), (3, 3)))
                assert_same_fit(s, fit(data, k=2, r=3, batch=batch))

    def test_rank_selection_excludes_regression_rows(self):
        panel = factor_panel(120, 30, 2)
        panel[80:] = np.nan
        for batch in (None, 25):
            self.assertEqual(selected(panel, batch, n_train=80), 2)

    def test_noiseless_panels_select_the_exact_rank(self):
        # Neither a large mean nor a column with a much larger spread may turn
        # roundoff into a factor.
        shifted = 1e14 + factor_panel(300, 30, 14, noise=0)
        scaled = factor_panel(300, 30, 13, noise=0)
        scaled[:, 0] *= 1e8
        for panel, rank in ((shifted, 14), (scaled, 13)):
            for batch in (None, 30):
                with self.subTest(rank=rank, batch=batch), warnings.catch_warnings():
                    warnings.simplefilter("error")
                    self.assertEqual(selected(panel, batch), rank)

    def test_narrow_panels_keep_every_direction(self):
        # The last column is an exact sum. Roundoff, which grows with the means,
        # must not turn it into a direction. ICp1 would keep only one or two.
        for width, rank in ((12, 11), (13, 2)):
            half = np.round(100 * factor_panel(100, width, 1))
            half[:, -1] = half[:, 0] + half[:, 1]
            for mean, batch in ((0, None), (0, 30), (1e9, None), (1e9, 30)):
                with self.subTest(width=width, mean=mean, batch=batch):
                    panel = mean + np.vstack((half, -half))
                    self.assertEqual(selected(panel, batch), rank)

    def test_redundant_columns_do_not_change_narrow_panels(self):
        rng = np.random.default_rng(8)
        X = rng.normal(size=(300, 11))
        a = (X.sum(axis=1) + 4 * rng.normal(size=300) > 0).astype(int)
        M = rng.normal(size=(300, 1)) + a[:, None]
        y = X.sum(axis=1) + a + M[:, 0] + rng.normal(size=300)
        expected = fit((X, y, a, M), k=None)
        self.assertEqual(expected.rank_x, (11, 11))
        # Roundoff in the mean of the constant column must not matter either.
        for column in (np.full(300, 987.65), X[:, 0]):
            for batch in (None, 40):
                with self.subTest(constant=np.ptp(column) == 0, batch=batch):
                    wide = np.column_stack([X, column])
                    assert_same_fit(fit((wide, y, a, M), k=None, batch=batch), expected)

    def test_panel_without_common_factor_warns(self):
        panel = np.random.default_rng(5).normal(size=(200, 20))
        for batch in (None, 1):
            with self.subTest(batch=batch):
                with self.assertWarnsRegex(UserWarning, "No common factor found in X"):
                    self.assertEqual(selected(panel, batch), 1)

    def test_smallest_arm_limits_selected_ranks(self):
        # Each arm has 40 rows per fold, so each automatic rank is at most 10.
        a, train = np.empty(160), np.random.default_rng(0).permutation(160)
        a[train] = np.tile([0, 1], 80)
        X, M = np.random.default_rng(5).normal(size=(2, 160, 11))
        data = X, X[:, 0] + a + M[:, 0], a, M
        with self.assertWarnsRegex(UserWarning, "X reduced from 11 to 10"):
            s = fit(data, k=None, r=None)
        self.assertEqual((s.rank_x, s.rank_m), ((10, 10), (10, 10)))
        # Entering a selected rank changes neither the other rank nor the effects.
        assert_same_fit(s, fit(data, k=10, r=None))
        assert_same_fit(s, fit(data, k=None, r=10))
        # A larger given rank leaves less room.
        X = np.random.default_rng(6).normal(size=(160, 25))
        s = fit((X, *data[1:]), k=25, r=None)
        self.assertEqual((s.rank_x, s.rank_m), ((25, 25), (5, 5)))

    def test_rank_fields_are_optional(self):
        s = MediationEffects(1.0, 5.0, 9.0)
        self.assertEqual((s.te, s.rank_x, s.rank_m), (8.0, None, None))
