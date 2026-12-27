"""End-to-end eight-reference acceptance tests; run through mixedprec-test."""
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

ROOT = Path(os.environ.get('MIXPREC_ROOT', Path(__file__).resolve().parent.parent))
HARTREE_TO_KJ_MOL = 2625.4996394798254
TIGHT = os.environ.get('MIXPREC_TIGHT') == '1'
SYSTEMS = os.environ.get('MIXPREC_TEST_SYSTEMS', 'M,B1,B2,K1b').split(',')
SOLVENTS = os.environ.get('MIXPREC_TEST_SOLVENTS', 'none,smd').split(',')
KEYS = [f'{system}_{solvent}' for solvent in SOLVENTS for system in SYSTEMS]
RUN_TAG = os.environ.get('MIXPREC_TEST_TAG', '')


def load(path):
    records = {}
    for line in path.read_text().splitlines():
        item = json.loads(line)
        records[item['key']] = item
    return records


def run_lane(lane):
    suffix = 'tight_' if TIGHT else ''
    run_suffix = f'_{RUN_TAG}' if RUN_TAG else ''
    output = ROOT/'out'/f'test_eight_{suffix}{lane}{run_suffix}.jsonl'
    output.parent.mkdir(exist_ok=True)
    output.unlink(missing_ok=True)
    cache_mib = os.environ.get('MIXPREC_CDERI_CACHE_MIB')
    if cache_mib is None:
        import cupy as cp
        total_gib = cp.cuda.runtime.getDeviceProperties(0)['totalGlobalMem']/2**30
        cache_mib = 0 if 10 <= total_gib < 20 else 1280
    for solvent in SOLVENTS:
        for system in SYSTEMS:
            command = [
                sys.executable, str(ROOT/'scripts'/'bench_stage2.py'),
                '--sys', system, '--solv', solvent, '--lane', lane,
                '--repeat', '2', '--stage', '3', '--tag', '_test',
                '--out', str(output),
            ]
            if TIGHT:
                command += ['--conv', '1e-10', '--conv-grad', '1e-5']
            if lane == 'gemmul8':
                command += ['--cderi', '1', '--gradient', '1',
                            '--cderi-cache-mib', str(cache_mib)]
            result = subprocess.run(command, text=True, capture_output=True)
            if result.returncode:
                raise RuntimeError(
                    f'{system} {solvent} {lane} failed:\n{result.stdout}\n{result.stderr}')
    return load(output)


class EightReferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fp64 = run_lane('fp64')
        cls.gemmul8 = run_lane('gemmul8')

    def test_energy_gradient_and_cycles(self):
        self.assertEqual(set(KEYS), set(self.fp64))
        self.assertEqual(set(KEYS), set(self.gemmul8))
        for key in KEYS:
            with self.subTest(case=key):
                ref_record, test_record = self.fp64[key], self.gemmul8[key]
                ref, test = ref_record['measured'], test_record['measured']
                self.assertTrue(ref['converged'])
                self.assertTrue(test['converged'])
                self.assertEqual(ref['n_scf'], test['n_scf'])
                de = abs(test['E_total']-ref['E_total'])
                dg = float(np.abs(np.asarray(test_record['gradients'][-1])
                                  - np.asarray(ref_record['gradients'][-1])).max())
                self.assertLessEqual(de, 1e-6, f'{key}: |dE|={de:.3e} Eh')
                self.assertLessEqual(dg, 1e-5, f'{key}: max|dgrad|={dg:.3e}')

    def test_b2_minus_b1(self):
        for solvent in SOLVENTS:
            if f'B1_{solvent}' not in KEYS or f'B2_{solvent}' not in KEYS:
                self.skipTest('B1 and B2 are both required for the gap assertion')
            with self.subTest(solvent=solvent):
                b1r = self.fp64[f'B1_{solvent}']['measured']['E_total']
                b2r = self.fp64[f'B2_{solvent}']['measured']['E_total']
                b1t = self.gemmul8[f'B1_{solvent}']['measured']['E_total']
                b2t = self.gemmul8[f'B2_{solvent}']['measured']['E_total']
                error = ((b2t-b1t)-(b2r-b1r))*HARTREE_TO_KJ_MOL
                self.assertLessEqual(abs(error), .05, f'B2-B1 error={error:.3e} kJ/mol')

    def test_hook_interception(self):
        for key in KEYS:
            with self.subTest(case=key):
                stats = self.gemmul8[key]['measured']['gemmul8_stats']
                self.assertTrue(stats['hook_verified'])
                self.assertGreater(stats['emulated_gemm_calls'], 0)


if __name__ == '__main__':
    unittest.main()
