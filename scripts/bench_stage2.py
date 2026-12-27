#!/usr/bin/env python
"""Second-run FP64/GEMMul8 energy and gradient benchmark for stage 2."""
import argparse
import ctypes
import json
import math
import os
import sys
import threading
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

parser = argparse.ArgumentParser()
parser.add_argument('--sys', required=True, choices=('M', 'B1', 'B2', 'K1b'))
parser.add_argument('--solv', required=True, choices=('none', 'smd'))
parser.add_argument('--lane', required=True, choices=('fp64', 'gemmul8', 'dynamic'))
parser.add_argument('--repeat', type=int, default=2)
parser.add_argument('--profile', type=int, default=0)
parser.add_argument('--conv', type=float, default=1e-8)
parser.add_argument('--conv-grad', type=float, default=None)
parser.add_argument('--moduli', type=int, default=14)
parser.add_argument('--fastmode', type=int, default=1)
parser.add_argument('--cderi', type=int, default=0)
parser.add_argument('--min-flops', type=float, default=5e7)
parser.add_argument('--jk-min-nao', type=int, default=0)
parser.add_argument('--workspace-gib', type=float, default=0.25)
parser.add_argument('--gradient', type=int, default=0)
parser.add_argument('--ao-cache-mib', type=float, default=0)
parser.add_argument('--k-aux-block', type=int, default=128)
parser.add_argument('--k-layout', choices=('copy', 'direct'), default='copy')
parser.add_argument('--k-direct-emulate', type=int, default=1)
parser.add_argument('--cderi-cache-mib', type=float, default=0)
parser.add_argument('--stage', type=int, default=2)
parser.add_argument('--tag', default='')
parser.add_argument('--switch-tol', type=float, default=1e-4)
parser.add_argument('--out', required=True)
args = parser.parse_args()

import cupy as cp
import pynvml
from pyscf import gto, lib
from pyscf.dispersion import dftd3, dftd4
import gpu4pyscf
from gpu4pyscf import dft

LEVEL = 'b3lypd4' if args.sys == 'K1b' else 'wb97xd3'
XC = 'b3lyp5' if LEVEL == 'b3lypd4' else 'HYB_GGA_XC_WB97X_D3'
BASIS = 'def2-tzvp' if LEVEL == 'b3lypd4' else '6-31+g(d,p)'
CHARGE = -1 if args.sys in ('B1', 'B2') else 0
KEY = f'{args.sys}_{args.solv}'

lines = open(f'{ROOT}/ref/geom/{args.sys}.xyz').read().splitlines()
natm = int(lines[0])
atoms = [line.split() for line in lines[2:2+natm]]
atoms = [(x[0], [float(v) for v in x[1:4]]) for x in atoms]
mol = gto.M(atom=atoms, unit='Angstrom', basis=BASIS, charge=CHARGE,
            spin=0, cart=False, verbose=0)


def dispersion():
    if LEVEL == 'wb97xd3':
        disp = dftd3.DFTD3Dispersion(mol, 'b3lyp', version='d3zero', atm=False)
        lib3 = dftd3.libdftd3
        lib3.dftd3_new_zero_damping.restype = dftd3._d3_p
        lib3.dftd3_delete_param(ctypes.byref(disp._param))
        err = lib3.dftd3_new_error()
        double = ctypes.c_double
        disp._param = lib3.dftd3_new_zero_damping(
            err, double(1.0), double(1.0), double(0.0), double(1.281),
            double(1.094), double(14.0))
        dftd3.error_check(err)
        lib3.dftd3_delete_error(ctypes.byref(err))
    else:
        disp = dftd4.DFTD4Dispersion(mol, xc='b3lyp', atm=True)
    result = disp.get_dispersion(grad=True)
    return float(result['energy']), np.asarray(result['gradient'])


pynvml.nvmlInit()
visible = os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')[0]
if visible.startswith('GPU-'):
    handle = pynvml.nvmlDeviceGetHandleByUUID(visible)
else:
    handle = pynvml.nvmlDeviceGetHandleByIndex(int(visible))
device_name = pynvml.nvmlDeviceGetName(handle)
peak = {'nvml': 0, 'pool': 0}
stop = False


def poll_memory():
    pid = os.getpid()
    while not stop:
        try:
            for proc in pynvml.nvmlDeviceGetComputeRunningProcesses(handle):
                if proc.pid == pid and proc.usedGpuMemory:
                    peak['nvml'] = max(peak['nvml'], proc.usedGpuMemory)
        except pynvml.NVMLError:
            pass
        peak['pool'] = max(peak['pool'], cp.get_default_memory_pool().total_bytes())
        time.sleep(.05)


threading.Thread(target=poll_memory, daemon=True).start()
parts = {}
calls = {}
phase = 'scf'
timer_stack = []


def timed(key, fn, *fn_args, **fn_kwargs):
    cp.cuda.Device().synchronize()
    t0 = time.perf_counter()
    timer_stack.append(0.0)
    try:
        return fn(*fn_args, **fn_kwargs)
    finally:
        cp.cuda.Device().synchronize()
        elapsed = time.perf_counter() - t0
        child = timer_stack.pop()
        full_key = f'{phase}_{key}'
        parts[full_key] = parts.get(full_key, 0) + elapsed - child
        calls[full_key] = calls.get(full_key, 0) + 1
        if timer_stack:
            timer_stack[-1] += elapsed


def install_timers():
    from gpu4pyscf.df import df as df_mod
    from gpu4pyscf.df import df_jk
    from gpu4pyscf.dft import numint
    from gpu4pyscf.scf import hf as scf_hf
    from gpu4pyscf.lib import diis as lib_diis
    from gpu4pyscf.solvent import pcm as solvent_pcm
    from gpu4pyscf.solvent import smd as solvent_smd
    from gpu4pyscf.grad import rhf as grad_rhf
    from gpu4pyscf.grad import rks as grad_rks
    from gpu4pyscf.df.grad import rhf as df_grad_rhf
    from gpu4pyscf.df.grad import rks as df_grad_rks

    def wrap(container, name, key):
        original = getattr(container, name)
        def wrapper(*fn_args, **fn_kwargs):
            return timed(key, original, *fn_args, **fn_kwargs)
        setattr(container, name, wrapper)

    wrap(df_mod.DF, 'build', 'cderi')
    wrap(df_jk, 'get_jk', 'jk')
    wrap(numint.NumInt, 'nr_rks', 'xc')
    wrap(scf_hf.SCF, 'eig', 'diag')
    wrap(lib_diis.DIIS, 'update', 'diis')
    wrap(solvent_pcm.PCM, 'kernel', 'pcm')
    wrap(solvent_smd.SMD, 'kernel', 'pcm')
    wrap(solvent_pcm.PCM, 'build', 'pcm_build')
    wrap(solvent_smd.SMD, 'build', 'pcm_build')
    wrap(solvent_smd.SMD, 'get_cds', 'cds')
    wrap(grad_rhf.Gradients, '_hcore_energy', '1e')
    wrap(df_grad_rhf.Gradients, 'jk_energy_per_atom', 'jk')
    wrap(df_grad_rks.Gradients, 'jk_energy_per_atom', 'jk')
    wrap(grad_rks, 'get_exc_full_response', 'xc')
    wrap(grad_rks, 'get_exc', 'xc_no_response')
    wrap(solvent_pcm.PCM, 'grad', 'pcm')
    wrap(solvent_smd.SMD, 'grad', 'pcm')


lane = None
if args.lane == 'gemmul8':
    from mixedprec import gemmul8 as lane
    lane.install(cderi=bool(args.cderi), moduli=args.moduli,
                 fastmode=bool(args.fastmode), min_flops=args.min_flops,
                 workspace_gib=args.workspace_gib, jk_min_nao=args.jk_min_nao,
                 gradient=bool(args.gradient), ao_cache_mib=args.ao_cache_mib,
                 k_aux_block=args.k_aux_block, k_layout=args.k_layout,
                 k_direct_emulate=bool(args.k_direct_emulate),
                 cderi_cache_mib=args.cderi_cache_mib)
elif args.lane == 'dynamic':
    from mixedprec import dynamic as lane
    lane.install()

if args.profile:
    install_timers()


def one_run():
    global phase
    parts.clear()
    calls.clear()
    phase = 'scf'
    mf = dft.RKS(mol, xc=XC).density_fit(auxbasis='def2-universal-jkfit')
    mf.grids.atom_grid = (99, 590)
    mf.conv_tol = args.conv
    mf.conv_tol_grad = args.conv_grad
    mf.max_cycle = 100
    if args.solv == 'smd':
        mf = mf.SMD()
        mf.with_solvent.solvent = 'water'
        if args.sys == 'K1b':
            mf.with_solvent.lebedev_order = 17
    history = []
    def callback(env):
        history.append({
            'cycle': env['cycle'] + 1, 'e_tot': float(env['e_tot']),
            'delta_e': abs(float(env['e_tot'] - env['last_hf_e'])),
            'norm_gorb': float(env['norm_gorb']),
        })

    mf.callback = callback
    cp.cuda.Device().synchronize()
    t0 = time.perf_counter()
    if args.lane == 'gemmul8':
        e_scf = lane.gemmul8_kernel(mf)
    elif args.lane == 'dynamic':
        saved_callback = mf.callback
        e_scf = lane.dynamic_kernel(mf, switch_tol=args.switch_tol)
        assert mf.converged
        history = mf.dynamic_precision['history']
        mf.callback = saved_callback
    else:
        e_scf = mf.kernel()
    cp.cuda.Device().synchronize()
    t1 = time.perf_counter()

    phase = 'gradient'
    gm = mf.nuc_grad_method()
    gm.grid_response = True
    grad = gm.kernel()
    grad = cp.asnumpy(grad) if hasattr(grad, 'get') else np.asarray(grad)
    cp.cuda.Device().synchronize()
    t2 = time.perf_counter()
    e_disp, g_disp = dispersion()
    t3 = time.perf_counter()
    grad += g_disp
    return {
        'converged': bool(mf.converged), 'e_scf': float(e_scf),
        'e_disp': e_disp, 'E_total': float(e_scf + e_disp),
        't_scf_s': t1-t0, 't_grad_s': t2-t1, 't_step_s': t2-t0,
        't_disp_s': t3-t2, 'n_scf': len(history), 'history': history,
        'parts_s': {k: round(v, 6) for k, v in parts.items()},
        'calls': dict(calls), 'gradient': grad,
        'gemmul8_stats': lane.get_stats() if args.lane == 'gemmul8' else None,
    }


references = json.load(open(f'{ROOT}/ref/refs.json'))
reference = references[KEY]
reference_gradient = np.load(f'{ROOT}/ref/grad/{KEY}.npy')
runs = []
gradient_values = []
os.makedirs(os.path.dirname(args.out), exist_ok=True)
for run in range(args.repeat):
    cp.get_default_memory_pool().free_all_blocks()
    peak['nvml'] = peak['pool'] = 0
    result = one_run()
    time.sleep(.2)
    gradient = result.pop('gradient')
    result['peak_gpu_MiB'] = peak['nvml'] / 2**20
    result['peak_pool_MiB'] = peak['pool'] / 2**20
    result['dE_total_vs_stage0_Eh'] = result['E_total'] - reference['E_total']
    result['dgrad_vs_stage0_max_Eh_bohr'] = float(
        np.abs(gradient-reference_gradient).max())
    result['grad_max_Eh_bohr'] = float(np.abs(gradient).max())
    grad_path = (f'{ROOT}/out/stage{args.stage}_grad_{args.lane}_{KEY}_c{args.conv:.0e}'
                 f'_m{args.moduli}_cd{args.cderi}{args.tag}_run{run}.npy')
    np.save(grad_path, gradient)
    gradient_values.append(gradient.tolist())
    runs.append(result)
    print(json.dumps({
        'sys': args.sys, 'solv': args.solv, 'lane': args.lane, 'run': run,
        'E_total': result['E_total'], 'dE_stage0': result['dE_total_vs_stage0_Eh'],
        'dgrad_stage0': result['dgrad_vs_stage0_max_Eh_bohr'],
        't_scf': result['t_scf_s'], 't_grad': result['t_grad_s'],
        'n_scf': result['n_scf'], 'peak_MiB': result['peak_gpu_MiB'],
    }), flush=True)

stop = True
output = {
    'stage': args.stage, 'key': KEY, 'sys': args.sys, 'solv': args.solv,
    'lane': args.lane, 'level': LEVEL, 'charge': CHARGE,
    'natm': mol.natm, 'nao': mol.nao, 'grid': '99,590', 'grid_response': True,
    'conv_tol': args.conv,
    'conv_tol_grad': args.conv_grad if args.conv_grad is not None else math.sqrt(args.conv),
    'smd_lebedev_order': 17 if KEY == 'K1b_smd' else (29 if args.solv == 'smd' else None),
    'df': 'RI-JK def2-universal-jkfit', 'moduli': args.moduli,
    'fastmode': bool(args.fastmode), 'cderi': bool(args.cderi),
    'min_flops': args.min_flops, 'jk_min_nao': args.jk_min_nao,
    'workspace_gib': args.workspace_gib, 'gradient': bool(args.gradient),
    'ao_cache_mib': args.ao_cache_mib, 'k_aux_block': args.k_aux_block,
    'k_layout': args.k_layout, 'k_direct_emulate': bool(args.k_direct_emulate),
    'cderi_cache_mib': args.cderi_cache_mib, 'tag': args.tag,
    'device': device_name, 'gpu4pyscf': gpu4pyscf.__version__,
    'omp': lib.num_threads(), 'profile': bool(args.profile),
    'ld_preload': os.environ.get('LD_PRELOAD'),
    'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    'reference_stage0': reference, 'runs': runs, 'measured': runs[-1],
    'gradients': gradient_values,
}
with open(args.out, 'a') as handle_out:
    handle_out.write(json.dumps(output) + '\n')
print(json.dumps({'key': KEY, 'lane': args.lane, 'complete': True,
                  'out': args.out}), flush=True)
