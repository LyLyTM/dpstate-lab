import math
import unittest
from fractions import Fraction as F

from dpstate.core import (
    affected_fraction,
    auc,
    bucket_entropy,
    decay_differences,
    delayed_differences,
    delta_gaussian,
    delta_naive,
    delta_trigger,
    epsilon_gaussian,
    epsilon_trigger,
    erase_threshold,
    loss_scale_differences,
    loss_scale_steps,
    mu_for_auc,
    quantisation_mse,
    quantize,
    rowwise_differences,
    scale_bucket,
    separation,
    separation_sq,
    shared_batch_difference,
    step_difference,
    vector_difference,
)

G = F(1, 4)      # benign per-step gradient component
M = 8            # mantissa levels (FP8-like toy)
BENIGN = F(1, 4)  # benign amax


class TestQuantize(unittest.TestCase):
    def test_grid_points_exact(self):
        for k in range(-M, M + 1):
            x = F(k, M)  # scale 1 grid
            self.assertEqual(quantize(x, F(1), M), x)

    def test_saturation(self):
        self.assertEqual(quantize(F(100), F(2), M), F(2))
        self.assertEqual(quantize(F(-100), F(2), M), F(-2))

    def test_ties_away_from_zero(self):
        # step = 1/2, g = 1/4 is exactly half a step
        self.assertEqual(quantize(G, F(4), M), F(1, 2))
        self.assertEqual(quantize(-G, F(4), M), F(-1, 2))

    def test_erase_threshold(self):
        self.assertEqual(erase_threshold(G, M), F(4))
        self.assertNotEqual(quantize(G, F(4), M), 0)   # tie survives
        self.assertEqual(quantize(G, F(4001, 1000), M), 0)
        for levels in (2, 4, 8, 16, 256):
            thr = erase_threshold(G, levels)
            self.assertEqual(quantize(G, thr + F(1, 1000), levels), 0)

    def test_fewer_levels_erase_sooner(self):
        thresholds = [erase_threshold(G, m) for m in (2, 4, 8, 16, 256)]
        self.assertEqual(thresholds, sorted(thresholds))
        self.assertEqual(thresholds[0], F(1))
        self.assertEqual(thresholds[-1], F(128))

    def test_difference_nonmonotone_in_record_amax(self):
        diffs = {a: step_difference(G, F(a), BENIGN, M)
                 for a in (1, 2, 3, 4, 5, 32)}
        self.assertEqual(diffs[1], 0)
        self.assertEqual(diffs[2], 0)
        self.assertEqual(diffs[3], F(-1, 8))  # overshoot: sign reversal
        self.assertEqual(diffs[4], F(-1, 4))
        self.assertEqual(diffs[5], F(1, 4))   # erased
        self.assertEqual(diffs[32], F(1, 4))


class TestDelayedBuffer(unittest.TestCase):
    def test_sqrt_horizon_separation(self):
        for h in (16, 32, 64, 128, 256, 1024):
            diffs = delayed_differences(G, F(32), BENIGN, h, M, h)
            self.assertEqual(separation_sq(diffs), F(h, 16))
            self.assertAlmostEqual(separation(diffs), math.sqrt(h) / 4)

    def test_influence_ends_exactly_at_horizon(self):
        diffs = delayed_differences(G, F(32), BENIGN, 10, M, 25)
        self.assertTrue(all(d == G for d in diffs[:10]))
        self.assertTrue(all(d == 0 for d in diffs[10:]))

    def test_breaks_two_c_bound(self):
        # C = 1, g = C/4: R > 2C iff H > 64
        r64 = separation(delayed_differences(G, F(32), BENIGN, 64, M, 64))
        r65 = separation(delayed_differences(G, F(32), BENIGN, 65, M, 65))
        self.assertEqual(r64, 2.0)
        self.assertGreater(r65, 2.0)

    def test_rowwise_zero_leakage(self):
        diffs = rowwise_differences(G, 256, M, 256)
        self.assertEqual(separation_sq(diffs), 0)

    def test_flush_caps_reach(self):
        for flush in (1, 4, 16, 64):
            diffs = delayed_differences(G, F(32), BENIGN, 256, M, 256,
                                        flush_every=flush)
            self.assertAlmostEqual(separation(diffs), math.sqrt(flush) / 4)

    def test_amax_cap_bounds_coefficient_not_growth(self):
        # cap = C = 1, g = 3/16: per-step diff exactly cap/(2M) = 1/16,
        # still growing like sqrt(H)
        g = F(3, 16)
        for h in (64, 256):
            diffs = delayed_differences(g, F(1024), g, h, M, h,
                                        amax_cap=F(1))
            self.assertEqual(abs(diffs[0]), F(1, 16))
            self.assertAlmostEqual(separation(diffs), math.sqrt(h) / 16)

    def test_amax_cap_nonmonotone(self):
        g = F(3, 16)
        diffs = {}
        for cap in (F(1, 2), F(1), F(3, 2), F(2), F(3), F(4)):
            d = delayed_differences(g, F(1024), g, 4, M, 4, amax_cap=cap)
            diffs[cap] = d[0]
        self.assertEqual(diffs[F(1, 2)], 0)
        self.assertEqual(diffs[F(1)], F(-1, 16))
        self.assertEqual(diffs[F(3, 2)], 0)
        self.assertEqual(diffs[F(3)], F(-3, 16))
        self.assertEqual(diffs[F(4)], F(3, 16))

    def test_decay_state_duration(self):
        # rho = 1/2, A = 32: scales 16, 8, 4 (tie, overshoot), then <= 2
        diffs = decay_differences(G, F(32), BENIGN, F(1, 2), M, 10)
        self.assertEqual(diffs[:3], [F(1, 4), F(1, 4), F(-1, 4)])
        self.assertTrue(all(d == 0 for d in diffs[3:]))
        # slower decay reaches further
        slow = decay_differences(G, F(32), BENIGN, F(9, 10), M, 400)
        last = max(i + 1 for i, d in enumerate(slow) if d != 0)
        self.assertEqual(last, 46)

    def test_affected_fraction(self):
        self.assertEqual(affected_fraction(F(1, 2), 1), F(1, 2))
        self.assertEqual(affected_fraction(F(1, 2), 2), F(3, 4))
        frac = affected_fraction(F(1, 100), 256)
        self.assertAlmostEqual(float(frac), 0.923685016093406, places=12)
        self.assertGreater(float(frac) / 0.01, 92)


class TestSharedScale(unittest.TestCase):
    def test_sum_difference_grows_with_batch(self):
        for n in (2, 4, 8, 9, 16, 64, 256):
            d = shared_batch_difference(n, G, F(32), F(32), F(1), M)
            self.assertEqual(d, F(n, 4))

    def test_mean_difference_does_not_vanish(self):
        for n in (8, 64, 1024):
            d = shared_batch_difference(n, G, F(32), F(32), F(1), M)
            self.assertEqual(d / n, G)          # constant in n
            self.assertGreaterEqual(d / n, F(2, n))  # nominal mean bound 2C/n
            if n > 8:
                self.assertGreater(d, 2)        # sum breaks replace-one 2C

    def test_no_shared_scale_no_break(self):
        # record amax equal to benign amax: only its own clipped row moves
        d = shared_batch_difference(64, G, F(1), BENIGN, F(1), M)
        self.assertLessEqual(abs(d), 2)


class TestLossScale(unittest.TestCase):
    def test_halving_and_recovery(self):
        steps = loss_scale_steps(True, 16, 20)
        self.assertEqual(steps[:16], [F(2)] * 16)
        self.assertEqual(steps[16:], [F(1)] * 4)
        self.assertEqual(loss_scale_steps(False, 16, 5), [F(1)] * 5)

    def test_separation_over_growth_interval(self):
        diffs = loss_scale_differences(F(3, 16), F(1, 4), 16, 20)
        self.assertEqual(diffs[:16], [F(1, 4)] * 16)
        self.assertTrue(all(d == 0 for d in diffs[16:]))
        self.assertEqual(separation(diffs[:16]), 1.0)

    def test_some_gradients_immune(self):
        # g on both lattices: halving the loss scale changes nothing
        diffs = loss_scale_differences(F(7, 16), F(1, 4), 16, 16)
        self.assertTrue(all(d == 0 for d in diffs))


class TestVectorAndUtility(unittest.TestCase):
    def test_whole_row_erased(self):
        for d in (1, 4, 16, 64):
            benign = [G] * d
            diffs = vector_difference(benign, F(32), M)
            self.assertEqual(diffs, [G] * d)
            # separation equals the full benign row norm
            self.assertAlmostEqual(separation(diffs), math.sqrt(d) / 4)

    def test_mse_ordering(self):
        row = [F(1), F(1, 2), F(1, 4), F(1, 8), F(1, 16)]
        own = quantisation_mse(row, F(1), M)
        shared = quantisation_mse(row, F(32), M)
        stale = quantisation_mse(row, F(1, 4), M)
        self.assertEqual(own, F(1, 1280))
        self.assertEqual(shared, F(341, 1280))
        self.assertEqual(stale, F(1, 8))
        self.assertLess(own, stale)
        self.assertLess(stale, shared)

    def test_stale_scale_saturates_on_growth(self):
        self.assertEqual(quantize(F(4), F(1, 4), M), F(1, 4))
        self.assertEqual(quantize(F(4), F(4), M), F(4))


class TestScaleChannel(unittest.TestCase):
    def test_bucket(self):
        self.assertEqual(scale_bucket(F(1)), 0)
        self.assertEqual(scale_bucket(F(3, 2)), 1)
        self.assertEqual(scale_bucket(F(2)), 1)
        self.assertEqual(scale_bucket(F(5, 2)), 2)
        self.assertEqual(scale_bucket(F(1, 2)), -1)
        self.assertEqual(scale_bucket(F(3, 4)), 0)

    def test_bucket_entropy(self):
        amaxes = [F(2) ** k for k in range(11)]
        probs = [F(1, 11)] * 11
        self.assertAlmostEqual(bucket_entropy(amaxes, probs),
                               math.log2(11), places=12)
        # same bucket: scale reveals nothing
        same = [F(5, 4), F(3, 2), F(7, 4)]
        self.assertAlmostEqual(
            bucket_entropy(same, [F(1, 3)] * 3), 0.0, places=12)


class TestPrivacyProfile(unittest.TestCase):
    def test_auc(self):
        self.assertAlmostEqual(auc(0.0), 0.5)
        self.assertAlmostEqual(auc(4.0), 0.9976611325094764, places=12)
        for target in (0.744, 0.820, 0.922):
            self.assertAlmostEqual(auc(mu_for_auc(target)), target, places=9)

    def test_delta_gaussian_roundtrip(self):
        for mu in (0.5, 1.0, 2.0, 4.0):
            eps = epsilon_gaussian(1e-5, mu)
            self.assertAlmostEqual(delta_gaussian(eps, mu), 1e-5, delta=1e-9)

    def test_trigger_reduces_to_gaussian_at_q1(self):
        for eps in (0.1, 1.0, 3.0):
            self.assertAlmostEqual(delta_trigger(eps, 1.0, 4.0),
                                   delta_gaussian(eps, 4.0), places=12)

    def test_trigger_epsilon_inflation(self):
        # q = 0.01, sigma = 4C, H = 256: one trigger vs one subsampled step
        eps_trigger = epsilon_trigger(1e-5, 0.01, 1.0)
        eps_single = epsilon_trigger(1e-5, 0.01, 0.5)
        self.assertAlmostEqual(eps_trigger, 0.19945, places=4)
        self.assertAlmostEqual(eps_single, 0.02826, places=4)
        self.assertGreater(eps_trigger / eps_single, 7)

    def test_trigger_monotone_in_mu_and_q(self):
        base = delta_trigger(0.5, 0.01, 1.0)
        self.assertLess(base, delta_trigger(0.5, 0.01, 2.0))
        self.assertLess(base, delta_trigger(0.5, 0.1, 1.0))
        self.assertLess(delta_trigger(1.0, 0.01, 1.0), base)

    def test_naive_accountant_small(self):
        # one step, q = 1: naive model is exactly the Gaussian profile
        self.assertAlmostEqual(delta_naive(1.0, 1, 1.0, 2.0),
                               delta_gaussian(1.0, 2.0), places=9)
        # more steps at fixed q can only increase the divergence
        d8 = delta_naive(1.0, 8, 0.1, 0.5)
        d64 = delta_naive(1.0, 64, 0.1, 0.5)
        self.assertLess(d8, d64)


if __name__ == "__main__":
    unittest.main()
