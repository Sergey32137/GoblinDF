"""Forced prerequisite failures must announce and match an independent FP64 run."""
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

ROOT = Path(os.environ.get('MIXPREC_ROOT', Path(__file__).resolve().parent.parent))


def load(path):
    return json.loads(Path(path).read_text().splitlines()[-1])


class FallbackTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference = cls.run_lane('fp64')

    @staticmethod
    def run_lane(condition):
        output = ROOT/'out'/f'test_fallback_{condition}.jsonl'
        output.parent.mkdir(exist_ok=True)
        output.unlink(missing_ok=True)
        if condition == 'fp64':
            command = [
                sys.executable, str(ROOT/'scripts'/'bench_stage2.py'),
                '--sys', 'M', '--solv', 'none', '--lane', 'fp64', '--repeat', '1',
                '--stage', '3', '--tag', '_fallback_fp64', '--out', str(output),
            ]
        else:
            command = [
                sys.executable, str(ROOT/'tests'/'fallback_driver.py'),
                condition, str(output),
            ]
        env = os.environ.copy()
        env['GEMMUL8_NUM_MOD_D_GEMM'] = '0'
        result = subprocess.run(
            command, text=True, capture_output=True, env=env, cwd=ROOT)
        if result.returncode:
            raise RuntimeError(
                f'{condition} failed:\n{result.stdout}\n{result.stderr}')
        return load(output), result.stdout + result.stderr

    def assert_fallback(self, condition, reason):
        record, output = self.run_lane(condition)
        self.assertIn('mixedprec: GEMMul8 unavailable', output)
        self.assertIn('using plain FP64', output)
        self.assertIn(reason, output)
        stats = record['measured']['gemmul8_stats']
        self.assertEqual(stats['requested_lane'], 'gemmul8')
        self.assertEqual(stats['actual_lane'], 'fp64')
        self.assertEqual(stats['emulated_gemm_calls'], 0)
        self.assertFalse(stats['hook_verified'])
        ref, test = self.reference[0]['measured'], record['measured']
        self.assertAlmostEqual(test['E_total'], ref['E_total'], delta=2e-12)
        self.assertEqual(test['n_scf'], ref['n_scf'])
        np.testing.assert_allclose(
            record['gradients'], self.reference[0]['gradients'], rtol=0, atol=1e-9)

    def test_missing_library(self):
        self.assert_fallback('missing', 'library is missing')

    def test_old_cuda(self):
        self.assert_fallback('cuda', 'too old')

    def test_inactive_preload(self):
        self.assert_fallback('preload', 'preload is not active')

    def test_unsupported_card(self):
        self.assert_fallback('card', 'lacks the required INT8')

    def test_failed_check_returns_nonzero(self):
        env = os.environ.copy()
        env['MIXPREC_GEMMUL8_HOME'] = '/nonexistent'
        env['LD_PRELOAD'] = '/nonexistent/libgemmul8.so'
        result = subprocess.run(
            [sys.executable, '-m', 'mixedprec.check'], env=env,
            text=True, capture_output=True, cwd=ROOT)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('check failed:', result.stderr)


if __name__ == '__main__':
    unittest.main()
