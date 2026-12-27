"""Run one real M gas calculation with a forced GEMMul8 prerequisite failure."""
import contextlib
import os
from pathlib import Path
import runpy
import sys
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
condition = sys.argv[1]
output = sys.argv[2]
sys.path.insert(0, str(ROOT))
sys.argv = [
    'bench_stage2.py', '--sys', 'M', '--solv', 'none', '--lane', 'gemmul8',
    '--repeat', '1', '--stage', '3', '--tag', f'_fallback_{condition}',
    '--cderi', '1', '--gradient', '1', '--cderi-cache-mib', '1280',
    '--out', output,
]

patcher = contextlib.nullcontext()
if condition == 'missing':
    from mixedprec import gemmul8
    real_isfile = os.path.isfile

    def isfile(path):
        if str(path).endswith('libgemmul8.so'):
            return False
        return real_isfile(path)

    patcher = mock.patch.object(gemmul8.os.path, 'isfile', side_effect=isfile)
elif condition == 'cuda':
    import cupy as cp
    patcher = mock.patch.object(cp.cuda.runtime, 'runtimeGetVersion', return_value=12080)
elif condition == 'preload':
    os.environ.pop('LD_PRELOAD', None)
elif condition == 'card':
    import cupy as cp
    properties = dict(cp.cuda.runtime.getDeviceProperties(0))
    properties.update(major=7, minor=0)
    patcher = mock.patch.object(
        cp.cuda.runtime, 'getDeviceProperties', return_value=properties)
else:
    raise ValueError(condition)

with patcher:
    runpy.run_path(str(ROOT/'scripts'/'bench_stage2.py'), run_name='__main__')
