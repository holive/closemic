"""Exercise cache and device selection offline, without a model or a GPU."""
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from restore import clearvoice
from . import cache
from .engines import MetalError, select_device


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.src = self.folder / 'input.wav'
        self.out = self.folder / 'clean.wav'
        self.cache = self.folder / 'cache'
        sf.write(self.src, np.full(48000, .25), 48000)

    def test_cache_reuse_and_invalidation(self):
        def identity(x):
            return x
        identity.rate = 48000
        with patch('restore.engine', return_value=nullcontext(identity)) as load:
            def run():
                return clearvoice(self.src, self.out, self.folder, 'cpu', self.cache)
            self.assertEqual(run(), self.out)
            self.out.unlink()
            cached = run()
            self.assertTrue(cache.valid(cached))
            self.assertEqual(load.call_count, 1)
            self.assertNotEqual(cached, cache.cache_path(self.cache, self.src, 'mps'))
            cached.write_bytes(b'bad data')
            self.assertEqual(run(), self.out)
            self.assertTrue(cache.valid(cached))
            self.out.unlink()
            sf.write(self.src, np.full(48000, .4), 48000)
            self.assertEqual(run(), self.out)
            self.assertEqual(load.call_count, 3)

    def test_unavailable(self):
        with patch('torch.backends.mps.is_available', return_value=False):
            self.assertEqual(select_device('auto'), 'cpu')
            with self.assertRaises(RuntimeError):
                select_device('mps')

    def test_retry_restarts_and_never_publishes_partial_audio(self):
        def fail(x):
            raise MetalError('simulated')
        def identity(x):
            return x
        fail.rate = identity.rate = 48000
        with patch('restore.select_device', return_value='mps'), patch(
                'restore.engine', side_effect=[nullcontext(fail), nullcontext(identity)]) as load:
            clearvoice(self.src, self.out, self.folder, 'auto', self.cache)
            self.assertEqual([c.args[2] for c in load.call_args_list], ['mps', 'cpu'])
            np.testing.assert_array_equal(sf.read(self.out)[0], sf.read(self.src)[0])
            self.assertFalse(cache.valid(cache.cache_path(self.cache, self.src, 'mps')))
            self.assertTrue(cache.valid(cache.cache_path(self.cache, self.src, 'cpu')))

    def test_explicit_mps_does_not_retry(self):
        with patch('restore.select_device', return_value='mps'), patch(
                'restore.engine', side_effect=MetalError('simulated')) as load:
            with self.assertRaises(MetalError):
                clearvoice(self.src, self.out, self.folder, 'mps')
            self.assertEqual(load.call_count, 1)
