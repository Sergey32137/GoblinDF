"""One-minute end-to-end installation, FP64-agreement, and workspace checks."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(os.environ.get('MIXPREC_ROOT', Path(__file__).resolve().parent.parent))
EXPECTED_COMMIT = 'a94ac1c3d3b0d0e03d9613be2689a93a4c8c9239'


def check_platform(pynvml, proc_version=Path('/proc/version'),
                   wsl_dir=Path('/usr/lib/wsl')):
    version = pynvml.nvmlSystemGetDriverVersion()
    print(f'NVIDIA driver {version}', flush=True)
    try:
        is_wsl = 'microsoft' in proc_version.read_text().lower()
    except OSError:
        is_wsl = False
    if is_wsl or wsl_dir.exists():
        fail('WSL2 is not supported (stock GPU4PySCF 1.9.4 crashes in libxc on WSL2)')


def fail(message):
    print(f'check failed: {message}', file=sys.stderr, flush=True)
    raise RuntimeError(message)


def run_lane(lane):
    output = ROOT / 'out' / f'check_{lane}.jsonl'
    output.parent.mkdir(exist_ok=True)
    output.unlink(missing_ok=True)
    command = [
        sys.executable, str(ROOT / 'scripts' / 'bench_stage2.py'),
        '--sys', 'M', '--solv', 'none', '--lane', lane, '--repeat', '1',
        '--stage', '3', '--tag', '_check', '--out', str(output),
    ]
    if lane == 'gemmul8':
        command += ['--cderi', '1', '--gradient', '1',
                    '--cderi-cache-mib', '1280']
    result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode:
        print(result.stdout)
        print(result.stderr, file=sys.stderr)
        fail(f'{lane} calculation exited with status {result.returncode}')
    records = [json.loads(line) for line in output.read_text().splitlines()]
    return records[-1]


def run_workspace_check(limits, pairs, device_name):
    import cupy as cp
    from mixedprec import gemmul8

    try:
        gemmul8._verify_hook()
    except gemmul8.GEMMul8Unavailable as exc:
        fail(str(exc))
    print(f'Workspace check on {device_name}: alternating K1b J/K shapes '
          '137472x128x1074 and 1074x1074x16384.', flush=True)
    rng = cp.random.default_rng(1)
    a1 = rng.standard_normal((137472, 1074))
    b1 = rng.standard_normal((1074, 128))
    a2 = rng.standard_normal((1074, 16384))
    b2 = rng.standard_normal((16384, 1074))
    os.environ.update(GEMMUL8_NUM_MOD_D_GEMM='14',
                      GEMMUL8_FASTMODE_D_GEMM='1',
                      GEMMUL8_MEMORY_SAVING='1')
    rows = []
    print('| workspace (GiB) | ms per alternating pair |')
    print('|---:|---:|')
    for limit in limits:
        os.environ['GEMMUL8_MAX_WORKSIZE'] = str(int(limit * 2**30))
        for _ in range(2):
            c1 = a1 @ b1
            c2 = a2 @ b2
        samples = []
        for _ in range(3):
            start, stop = cp.cuda.Event(), cp.cuda.Event()
            start.record()
            for _ in range(pairs):
                c1 = a1 @ b1
                c2 = a2 @ b2
            stop.record()
            stop.synchronize()
            samples.append(cp.cuda.get_elapsed_time(start, stop) / pairs)
        elapsed = float(np.median(samples))
        rows.append((limit, elapsed))
        print(f'| {limit:g} | {elapsed:.3f} |', flush=True)
    best, elapsed = min(rows, key=lambda row: row[1])
    print(f'recommended: --workspace-gib {best:g} '
          f'(GEMMUL8_MAX_WORKSIZE={int(best * 2**30)}), {elapsed:.3f} ms/pair',
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', action='store_true',
                        help='time alternating J/K shapes instead of running M')
    parser.add_argument('--workspace-gib', type=float, nargs='+',
                        default=[0.125, 0.25, 0.5, 1.0])
    parser.add_argument('--pairs', type=int, default=3,
                        help='alternating pairs per timing sample (default: 3)')
    args = parser.parse_args()
    if args.pairs < 1 or any(x <= 0 for x in args.workspace_gib):
        fail('workspace limits and --pairs must be positive')
    try:
        import cupy as cp
        from cupy.cuda import runtime
        import gpu4pyscf
        import pyscf
        import pynvml
    except ImportError as exc:
        fail(f'missing Python dependency: {exc}')
    cuda = runtime.runtimeGetVersion()
    cuda_text = f'{cuda//1000}.{(cuda % 1000)//10}'
    if cuda < 13050:
        fail(f'CUDA runtime {cuda_text} is too old; need >= 13.5')
    if gpu4pyscf.__version__ != '1.9.4' or pyscf.__version__ != '2.15.1' or cp.__version__ != '14.3.0':
        fail(f'wrong versions: GPU4PySCF {gpu4pyscf.__version__}, PySCF {pyscf.__version__}, CuPy {cp.__version__}')
    home = Path(os.environ.get('MIXPREC_GEMMUL8_HOME', str(Path.home()/'opt'/'gemmul8')))
    library = home/'lib'/'libgemmul8.so'
    if not library.is_file():
        fail(f'missing {library}; run scripts/install.sh')
    if os.environ.get('LD_PRELOAD') != str(library):
        fail('start with the mixedprec-check launcher so LD_PRELOAD is set before Python')
    if (home/'.git').exists():
        commit = subprocess.check_output(
            ['git', '-C', str(home), 'rev-parse', 'HEAD'], text=True).strip()
        if commit != EXPECTED_COMMIT:
            fail(f'GEMMul8 commit {commit} is not validated commit {EXPECTED_COMMIT}')
    pynvml.nvmlInit()
    check_platform(pynvml)
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')[0]
    handle = (pynvml.nvmlDeviceGetHandleByUUID(visible) if visible.startswith('GPU-')
              else pynvml.nvmlDeviceGetHandleByIndex(int(visible)))
    free_gib = pynvml.nvmlDeviceGetMemoryInfo(handle).free/2**30
    if free_gib < 4:
        fail(f'only {free_gib:.1f} GiB GPU memory is free; need about 4 GiB for the check')
    if args.workspace:
        run_workspace_check(args.workspace_gib, args.pairs,
                            pynvml.nvmlDeviceGetName(handle))
        return
    print(f'GPU4PySCF {gpu4pyscf.__version__}, PySCF {pyscf.__version__}, '
          f'CuPy {cp.__version__}, CUDA runtime {cuda_text}; running M gas twice (FP64 and GEMMul8).',
          flush=True)
    fp64 = run_lane('fp64')
    test = run_lane('gemmul8')
    ref, measured = fp64['runs'][-1], test['runs'][-1]
    de = abs(measured['E_total']-ref['E_total'])
    dg = float(np.abs(np.asarray(test['gradients'][-1])
                      - np.asarray(fp64['gradients'][-1])).max())
    if not ref['converged'] or not measured['converged']:
        fail('SCF did not converge')
    if de > 1e-6:
        fail(f'energy disagreement {de:.3e} Eh exceeds 1e-6 Eh')
    if dg > 1e-5:
        fail(f'gradient disagreement {dg:.3e} Eh/bohr exceeds 1e-5 Eh/bohr')
    stats = measured['gemmul8_stats']
    if not stats['hook_verified'] or stats['emulated_gemm_calls'] == 0:
        fail('GEMMul8 did not intercept the expected cuBLAS calls')
    print(f'FP64 E = {ref["E_total"]:.13f} Eh; GEMMul8 E = {measured["E_total"]:.13f} Eh')
    print(f'|dE| = {de:.3e} Eh; max |dgradient| = {dg:.3e} Eh/bohr')
    print('works, answer agrees with FP64', flush=True)


if __name__ == '__main__':
    try:
        main()
    except RuntimeError:
        sys.exit(1)
