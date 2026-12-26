"""Offline checks for duration, overlap boundaries, silence and numerical stability."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import soundfile as sf

from restore import DEFAULT_MIX, blend_voice, render
from .profile import AdaptiveEQ


class Identity:
    rate = 48000

    def __call__(self, samples):
        return samples


class StreamTests(unittest.TestCase):
    def test_clearvoice_mix(self):
        self.assertEqual(DEFAULT_MIX, .85)
        for rate in (44100, 48000):
            with self.subTest(rate=rate), tempfile.TemporaryDirectory() as folder:
                src, clean, out = [Path(folder) / name for name in ('src.wav', 'clean.wav', 'out.wav')]
                # Different frequencies and levels reveal both weights and gain matching.
                t = np.arange(11 * rate) / rate
                x = np.sin(2 * np.pi * 200 * t)
                sf.write(src, np.column_stack((.2 * x, .6 * x)), rate, subtype='FLOAT')
                t = np.arange(11 * 48000) / 48000
                y = np.sin(2 * np.pi * 400 * t)
                sf.write(clean, .1 * y, 48000, subtype='FLOAT')
                for mix in (DEFAULT_MIX, 1):
                    blend_voice(src, clean, out, mix)
                    result, hz = sf.read(out)
                    self.assertEqual(hz, 48000)
                    self.assertEqual(len(result), len(t))
                    expected = .4 * (mix * y + (1 - mix) * np.sin(2 * np.pi * 200 * t))
                    np.testing.assert_allclose(result[32:-32], expected[32:-32], atol=.0005)

    def test_custom_profile(self):
        eq = AdaptiveEQ()
        for length in (13, 48000, 196000):
            silence = np.zeros(length, dtype='f')
            self.assertTrue(np.array_equal(silence, eq(silence)))
            pulse = silence.copy()
            pulse[len(pulse) // 2] = .6
            result = eq(pulse)
            self.assertEqual(result.shape, pulse.shape)
            self.assertTrue(np.isfinite(result).all())
            self.assertGreater(np.max(np.abs(result)), .01)

    def test_overlap(self):
        # Deterministic ramps expose missing or repeated samples at chunk edges.
        for excess in (0, 1, 480, 48000, 99000):
            n = 2 * 8 * Identity.rate + excess
            original = np.linspace(-.75, .75, n, dtype='f')
            for method in ('profile', 'resemble'):
                with self.subTest(excess=excess, method=method), tempfile.TemporaryDirectory() as folder:
                    source, target = [Path(folder) / path for path in ('in.wav', 'out.wav')]
                    sf.write(source, original, Identity.rate, subtype='FLOAT')
                    render(source, target, Identity(), method)
                    restored, rate = sf.read(target)
                    self.assertEqual(rate, Identity.rate)
                    np.testing.assert_allclose(original, restored, rtol=0, atol=1e-7)

    def test_resampling(self):
        with tempfile.TemporaryDirectory() as folder:
            source, target = [Path(folder) / path for path in ('in.wav', 'out.wav')]
            n = 44100 * 9 + 13
            sf.write(source, np.zeros((n, 2)), 44100)
            render(source, target, Identity(), 'profile')
            self.assertEqual(sf.info(target).frames, round(n * 48000 / 44100))


    def test_ranges(self):
        from .distant import read_intervals, blend
        self.assertEqual(read_intervals(['1.5-2.5'], 3), [(1.5, 2.5)])
        with self.assertRaises(ValueError):
            read_intervals(['0-1.3', '1.2-1.9'], 2)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / 'patch.wav'
            sf.write(dest, np.zeros(144000, dtype='f'), 48000, subtype='FLOAT')
            with sf.SoundFile(dest, 'r+') as f:
                blend(f, np.full(48000, .5, dtype='f'), 48000, 96000)
            data, _ = sf.read(dest)
            self.assertTrue(np.all(data[:48001] == 0))
            self.assertTrue(np.all(data[95999:] == 0))
            self.assertEqual(data[72000], .5)


if __name__ == '__main__':
    unittest.main()
