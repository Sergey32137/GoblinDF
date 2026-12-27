"""Package import must work without CUDA; check failures must reach shell callers."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from mixedprec import check as check_module

ROOT = Path(os.environ.get('MIXPREC_ROOT', Path(__file__).resolve().parent.parent))


class CheckTest(unittest.TestCase):
    def test_import_without_gpu(self):
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = ''
        result = subprocess.run(
            [sys.executable, '-c', 'import mixedprec; print(mixedprec.__file__)'],
            cwd=ROOT, env=env, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(str(ROOT), result.stdout)

    def test_linux_driver_allowed(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc_version = Path(tmp)/'version'
            proc_version.write_text('Linux server')
            nvml = mock.Mock()
            nvml.nvmlSystemGetDriverVersion.return_value = '595.112.07'
            with mock.patch('builtins.print') as output:
                check_module.check_platform(
                    nvml, proc_version=proc_version, wsl_dir=Path(tmp)/'wsl')
            output.assert_called_once_with('NVIDIA driver 595.112.07', flush=True)

    def test_wsl_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc_version = Path(tmp)/'version'
            wsl_dir = Path(tmp)/'wsl'
            nvml = mock.Mock()
            nvml.nvmlSystemGetDriverVersion.return_value = '610.88'
            for marker in ('microsoft', 'directory'):
                with self.subTest(marker=marker):
                    proc_version.write_text(
                        'Linux microsoft WSL2' if marker == 'microsoft' else 'Linux')
                    if marker == 'directory':
                        wsl_dir.mkdir()
                    with self.assertRaises(RuntimeError) as caught:
                        check_module.check_platform(
                            nvml, proc_version=proc_version, wsl_dir=wsl_dir)
                    self.assertIn('WSL2 is not supported', str(caught.exception))

    def test_goblindf_launcher_aliases(self):
        installer = (ROOT/'scripts'/'install.sh').read_text()
        for name, module in (('goblindf-check', 'mixedprec.check'),
                             ('goblindf-table', 'mixedprec.table')):
            self.assertIn(f'write_launcher {name} {module}', installer)
        self.assertIn('for test_name in mixedprec-test goblindf-test;', installer)

    def test_fail_returns_nonzero(self):
        result = subprocess.run(
            [sys.executable, '-c', 'from mixedprec.check import fail; fail("forced failure")'],
            cwd=ROOT, text=True, capture_output=True)
        self.assertEqual(result.returncode, 1)
        self.assertIn('check failed: forced failure', result.stderr)


if __name__ == '__main__':
    unittest.main()
