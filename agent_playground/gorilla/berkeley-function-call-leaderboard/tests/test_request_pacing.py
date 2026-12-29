import unittest

from bfcl_eval.request_pacing import SubmissionPacer


class _StubRandom:
    def __init__(self, value):
        self.value = value

    def expovariate(self, _rate):
        return self.value


class SubmissionPacerTest(unittest.TestCase):
    def test_disabled_without_rps(self):
        pacer = SubmissionPacer(None)

        self.assertFalse(pacer.enabled)
        self.assertTrue(pacer.can_submit(0.0))
        self.assertEqual(pacer.next_submit_delay(0.0), 0.0)

    def test_constant_distribution_uses_fixed_interval(self):
        pacer = SubmissionPacer(2.0, "constant")

        self.assertTrue(pacer.can_submit(0.0))
        pacer.on_submit(0.0)
        self.assertFalse(pacer.can_submit(0.49))
        self.assertTrue(pacer.can_submit(0.5))

    def test_poisson_distribution_uses_sampled_interval(self):
        pacer = SubmissionPacer(4.0, "poisson", rng=_StubRandom(0.25))

        pacer.on_submit(10.0)

        self.assertAlmostEqual(pacer.next_submit_delay(10.1), 0.15)
        self.assertTrue(pacer.can_submit(10.25))


if __name__ == "__main__":
    unittest.main()
