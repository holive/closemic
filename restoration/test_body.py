"""Bounds and silence handling for the optional recording-wide EQ."""
import unittest

import numpy as np

from .profile import FREQ, VoiceBody
from timbre import response


class BodyTests(unittest.TestCase):
    def test_pauses_and_full_voice(self):
        body = VoiceBody()
        z = np.zeros((len(FREQ), 100), dtype='complex64')
        body.observe(z)
        self.assertEqual(body.levels, [])
        z[np.searchsorted(FREQ, [140, 800])] = .1
        body.observe(z)
        np.testing.assert_array_equal(body.gains(), np.zeros(3))

    def test_thin_voice_and_outlier(self):
        body = VoiceBody()
        z = np.zeros((len(FREQ), 100), dtype='complex64')
        z[np.searchsorted(FREQ, 900)] = .1
        body.observe(z)
        body.observe(z)
        z[np.searchsorted(FREQ, 160)] = .2
        body.observe(z)
        np.testing.assert_allclose(body.gains(), [1.5, 3, 2])

    def test_bounds_and_bypass(self):
        for strength in (0, .5, 1):
            hz, original = response(strength, None)
            self.assertEqual(response(strength, np.zeros(3))[0], hz)
            f, adjusted = response(strength, VoiceBody.limits)
            extra = 20 * np.log10(adjusted / np.interp(f, hz, original))
            self.assertTrue(np.all(extra >= 0))
            np.testing.assert_array_equal(extra[(f <= 80) | (f >= 320)], 0)
            for lo, hi, cap in [(80, 120, 1.5), (120, 200, 3), (200, 320, 2)]:
                self.assertAlmostEqual(extra[(f >= lo) & (f <= hi)].max(), cap)
