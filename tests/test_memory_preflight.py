"""K1b memory preflight must stop before an opaque allocation failure."""
import types
import unittest
from unittest import mock

import cupy as cp
from mixedprec import gemmul8, gemmul8_gradient


class MemoryPreflightTest(unittest.TestCase):
    def test_low_memory_names_remedies(self):
        original = gemmul8._CONFIG.copy()
        try:
            gemmul8._CONFIG.update(gradient=True, cderi_cache_mib=1280)
            molecule = types.SimpleNamespace(nao=1074, callback=None)
            with mock.patch.object(gemmul8, '_FALLBACK_REASON', None):
                with mock.patch.object(gemmul8, '_verify_hook', return_value=None):
                    with mock.patch('cupy.cuda.runtime.memGetInfo',
                                    return_value=(int(2.9 * 2**30), 12 * 2**30)):
                        with self.assertRaises(MemoryError) as caught:
                            gemmul8.gemmul8_kernel(molecule)
            message = str(caught.exception)
            self.assertIn('insufficient free GPU memory', message)
            self.assertIn('cderi_cache_mib=0', message)
            self.assertIn('workspace_gib=0.25', message)
            self.assertIn('plain FP64', message)
        finally:
            gemmul8._CONFIG.clear()
            gemmul8._CONFIG.update(original)

    def test_gradient_memory_headroom_on_12_and_24_gib(self):
        original = gemmul8._CONFIG.copy()
        try:
            gemmul8._CONFIG.update(gradient=True, cderi_cache_mib=0)
            molecule = types.SimpleNamespace(nao=1074)
            for free, total in ((3.3, 12), (3.0, 12), (4, 24)):
                with self.subTest(free_gib=free, total_gib=total):
                    with mock.patch('cupy.get_default_memory_pool'):
                        with mock.patch('cupy.cuda.runtime.memGetInfo',
                                        return_value=(int(free * 2**30), total * 2**30)):
                            gemmul8.check_memory(molecule)
        finally:
            gemmul8._CONFIG.clear()
            gemmul8._CONFIG.update(original)

    def test_synthetic_cuda_oom_uses_same_remedies(self):
        molecule = types.SimpleNamespace(nao=1074)
        def fail():
            raise cp.cuda.memory.OutOfMemoryError(1, 2)
        with self.assertRaises(MemoryError) as caught:
            gemmul8.translate_memory_errors(molecule, fail)
        self.assertIn('CUDA out of memory', str(caught.exception))
        self.assertIn('cderi_cache_mib=0', str(caught.exception))
        self.assertIn('workspace_gib=0.25', str(caught.exception))
        self.assertIn('plain FP64', str(caught.exception))

    def test_gradient_cuda_oom_translation_synthetic(self):
        from gpu4pyscf.df.grad import rhf as df_grad_rhf
        original_energy = gemmul8_gradient._ORIGINAL_JK_ENERGY
        original_dot = cp.ndarray.dot
        original_contract = df_grad_rhf.contract
        left = cp.asarray([[1.0, 2.0]])
        right = cp.asarray([[3.0], [4.0]])
        try:
            gemmul8_gradient._ORIGINAL_JK_ENERGY = lambda vhfopt: left.dot(right)
            with mock.patch('mixedprec.gemmul8._gemm',
                            side_effect=cp.cuda.memory.OutOfMemoryError(1, 2)):
                with self.assertRaises(MemoryError) as caught:
                    gemmul8_gradient._jk_energy_per_atom(
                        types.SimpleNamespace(nao=1074))
            self.assertIn('CUDA out of memory', str(caught.exception))
            self.assertIn('cderi_cache_mib=0', str(caught.exception))
            self.assertIn('workspace_gib=0.25', str(caught.exception))
            self.assertIn('plain FP64', str(caught.exception))
            self.assertIs(cp.ndarray.dot, original_dot)
            self.assertIs(df_grad_rhf.contract, original_contract)
        finally:
            gemmul8_gradient._ORIGINAL_JK_ENERGY = original_energy
            cp.ndarray.dot = original_dot
            df_grad_rhf.contract = original_contract

    def test_failed_preload_does_not_claim_interception(self):
        original = gemmul8._FALLBACK_REASON
        molecule = types.SimpleNamespace(
            nao=1074, callback=None, kernel=mock.Mock(return_value=-1.0))
        try:
            gemmul8._FALLBACK_REASON = None
            with mock.patch.object(
                    gemmul8, '_verify_hook',
                    side_effect=gemmul8.GEMMul8Unavailable('preload is not active')):
                self.assertEqual(gemmul8.gemmul8_kernel(molecule), -1.0)
            stats = gemmul8.get_stats()
            self.assertEqual(stats['actual_lane'], 'fp64')
            self.assertEqual(stats['fallback_reason'], 'preload is not active')
            self.assertFalse(stats['hook_verified'])
            self.assertEqual(stats['emulated_gemm_calls'], 0)
        finally:
            gemmul8._FALLBACK_REASON = original
            gemmul8._reset_stats()

    def test_gradient_memory_boundary_10_gib(self):
        original = gemmul8._CONFIG.copy()
        try:
            gemmul8._CONFIG.update(gradient=True, cderi_cache_mib=0)
            molecule = types.SimpleNamespace(nao=1074)
            for total_gib, required_gib in ((9.99, 5.5), (10.0, 3.0), (10.01, 3.0)):
                total = int(total_gib * 2**30)
                required = int(required_gib * 2**30)
                for free, accepted in ((required, True), (required - 1, False)):
                    with self.subTest(total_gib=total_gib, required_gib=required_gib,
                                      accepted=accepted):
                        with mock.patch('cupy.get_default_memory_pool'):
                            with mock.patch('cupy.cuda.runtime.memGetInfo',
                                            return_value=(free, total)):
                                if accepted:
                                    gemmul8.check_memory(molecule)
                                else:
                                    with self.assertRaises(MemoryError) as caught:
                                        gemmul8.check_memory(molecule)
                                    self.assertIn(f'{required_gib:.1f} GiB required',
                                                  str(caught.exception))
        finally:
            gemmul8._CONFIG.clear()
            gemmul8._CONFIG.update(original)

    def test_fp64_fallback_skips_preflight(self):
        original = gemmul8._CONFIG.copy()
        try:
            gemmul8._CONFIG.update(gradient=True, cderi_cache_mib=1280)
            molecule = types.SimpleNamespace(
                nao=1074, callback=None, kernel=mock.Mock(return_value=-1.0))
            with mock.patch.object(gemmul8, '_FALLBACK_REASON', 'library is missing'):
                with mock.patch('cupy.cuda.runtime.memGetInfo') as memory:
                    self.assertEqual(gemmul8.gemmul8_kernel(molecule), -1.0)
            memory.assert_not_called()
            molecule.kernel.assert_called_once_with()
        finally:
            gemmul8._CONFIG.clear()
            gemmul8._CONFIG.update(original)


if __name__ == '__main__':
    unittest.main()
