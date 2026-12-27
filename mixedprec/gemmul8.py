"""GEMMul8 DF-RKS lane for unmodified GPU4PySCF 1.9.4.

The library must be loaded with LD_PRELOAD before Python starts. Scoped changes
to GEMMUL8_NUM_MOD_D_GEMM enable its cublasDgemm/cublasGemmEx hook only for the
selected contractions in this module. All other operations use their upstream code.
The DF, CDERI and opt-in gradient paths are adapted from Apache-2.0 GPU4PySCF 1.9.4.
"""
import contextlib
import copy
import ctypes
import os
import sys
import time

import cupy as cp
import numpy as np
from pyscf import lib

import gpu4pyscf
from gpu4pyscf.df import df as df_mod
from gpu4pyscf.df import df_jk
from gpu4pyscf.dft import numint
from gpu4pyscf.lib import logger, multi_gpu
from gpu4pyscf.lib.cupy_helper import (
    add_sparse, asarray, empty_mapped, ndarray, transpose_sum)

_ACTIVE = False
_FALLBACK_REASON = None
_ORIGINAL_GET_JK = None
_ORIGINAL_NR_RKS_TASK = None
_ORIGINAL_CDERI = None
_ORIGINAL_MP2_OVOV = None
_ORIGINAL_MP2_PAIR = None
_ORIGINAL_MP2_DECOMPOSE = None
_CONFIG = {
    'moduli': 14, 'fastmode': True, 'min_flops': 5e7,
    'workspace_gib': 0.25, 'cderi': False, 'jk_min_nao': 0,
    'k_aux_block': 128, 'gradient': False, 'ao_cache_mib': 0,
    'k_layout': 'copy', 'k_direct_emulate': True, 'cderi_cache_mib': 0,
    'mp2': False,
}
_STATS = {}
_CDERI_CACHE = {}


def _reset_stats():
    global _STATS
    _STATS = {
        'emulated_gemm_calls': 0, 'native_gemm_calls': 0,
        'layout_copies': 0, 'layout_copy_bytes': 0,
        'ao_evaluations': 0, 'ao_cache_hits': 0, 'ao_cache_bytes': 0,
        'persistent_cderi_blocks': 0, 'persistent_cderi_bytes': 0,
        'persistent_cderi_hits': 0,
        'gemm_shapes': {}, 'hook_verified': False,
        'mp2_ovov_calls': 0, 'mp2_pair_calls': 0, 'mp2_decompose_calls': 0,
        'mp2_ovov_s': 0.0, 'mp2_pair_s': 0.0, 'mp2_decompose_s': 0.0,
        'mp2_mixed_s': 0.0, 'mp2_reference_s': 0.0,
        'requested_lane': 'gemmul8',
        'actual_lane': 'fp64' if _FALLBACK_REASON is not None else 'gemmul8',
        'fallback_reason': _FALLBACK_REASON,
    }


_reset_stats()


def get_stats():
    stats = copy.deepcopy(_STATS)
    stats.update(_CONFIG)
    return stats


class GEMMul8Unavailable(RuntimeError):
    pass


def _set_fallback(reason):
    global _ACTIVE, _FALLBACK_REASON
    _ACTIVE = False
    _FALLBACK_REASON = reason
    _STATS.update(actual_lane='fp64', fallback_reason=reason,
                  hook_verified=False, emulated_gemm_calls=0)
    print(f'mixedprec: GEMMul8 unavailable ({reason}); using plain FP64.',
          file=sys.stderr, flush=True)


def _verify_hook():
    try:
        cuda = cp.cuda.runtime.runtimeGetVersion()
    except Exception as exc:
        raise GEMMul8Unavailable(f'CUDA runtime is unavailable: {exc}') from exc
    if cuda < 12090:
        cuda_text = f'{cuda//1000}.{(cuda % 1000)//10}'
        raise GEMMul8Unavailable(
            f'CUDA runtime {cuda_text} is too old; need >= 12.9')
    try:
        properties = cp.cuda.runtime.getDeviceProperties(0)
        capability = 10 * properties['major'] + properties['minor']
    except Exception as exc:
        raise GEMMul8Unavailable(f'no usable NVIDIA GPU: {exc}') from exc
    if capability < 75:
        raise GEMMul8Unavailable(
            f'compute capability {capability//10}.{capability%10} lacks '
            'the required INT8 tensor operations; need >= 7.5')
    preload = os.environ.get('LD_PRELOAD', '')
    paths = [x for x in preload.split(':') if x.endswith('libgemmul8.so')]
    if not paths:
        raise GEMMul8Unavailable(
            'preload is not active; start Python with '
            'LD_PRELOAD=/path/to/libgemmul8.so')
    if len(paths) != 1 or not os.path.isfile(paths[0]):
        raise GEMMul8Unavailable(
            f'library is missing: {paths[0] if paths else "libgemmul8.so"}')
    try:
        for symbol in ('cublasDgemm_v2', 'cublasGemmEx'):
            hooked = ctypes_cast_symbol(symbol, None)
            library = ctypes_cast_symbol(symbol, paths[0])
            if hooked != library:
                raise GEMMul8Unavailable(
                    f'preload is not active: {symbol} is not interposed')
    except GEMMul8Unavailable:
        raise
    except Exception as exc:
        raise GEMMul8Unavailable(f'cannot verify the preload: {exc}') from exc
    _STATS['hook_verified'] = True


def ctypes_cast_symbol(name, path):
    import ctypes
    handle = ctypes.CDLL(path) if path is not None else ctypes.CDLL(None)
    return ctypes.cast(getattr(handle, name), ctypes.c_void_p).value


def install(cderi=False, moduli=14, fastmode=True, min_flops=5e7,
            workspace_gib=0.25, jk_min_nao=0, gradient=False, ao_cache_mib=0,
            k_aux_block=128, k_layout='copy', k_direct_emulate=True,
            cderi_cache_mib=0, mp2=False):
    global _FALLBACK_REASON, _ORIGINAL_GET_JK, _ORIGINAL_NR_RKS_TASK
    if gpu4pyscf.__version__ != '1.9.4':
        raise RuntimeError(
            f'This module was validated only for GPU4PySCF 1.9.4, '
            f'not {gpu4pyscf.__version__}')
    if not 2 <= moduli <= 20:
        raise ValueError('FP64 GEMMul8 requires 2..20 moduli')
    if (min_flops < 0 or workspace_gib < 0 or jk_min_nao < 0
            or ao_cache_mib < 0 or cderi_cache_mib < 0 or k_aux_block <= 0):
        raise ValueError('Thresholds and workspace must be non-negative; K chunks must be positive')
    if k_layout not in ('copy', 'direct'):
        raise ValueError("k_layout must be 'copy' or 'direct'")
    _CONFIG.update(moduli=moduli, fastmode=bool(fastmode),
                   min_flops=min_flops, workspace_gib=workspace_gib,
                   cderi=bool(cderi), jk_min_nao=jk_min_nao,
                   gradient=bool(gradient), ao_cache_mib=ao_cache_mib,
                   k_aux_block=k_aux_block, k_layout=k_layout,
                   k_direct_emulate=bool(k_direct_emulate),
                   cderi_cache_mib=cderi_cache_mib, mp2=bool(mp2))
    try:
        _verify_hook()
    except GEMMul8Unavailable as exc:
        _set_fallback(str(exc))
        return
    _FALLBACK_REASON = None
    if _ORIGINAL_GET_JK is None:
        _ORIGINAL_GET_JK = df_jk.get_jk
        _ORIGINAL_NR_RKS_TASK = numint._nr_rks_task
        df_jk.get_jk = _get_jk_dispatch
        numint._nr_rks_task = _nr_rks_task_dispatch
    if cderi:
        _install_cderi()
    if gradient:
        from . import gemmul8_gradient
        gemmul8_gradient.install()
    if mp2:
        _install_mp2()


def _mp2_timed(name, original, *args, **kwargs):
    if not _ACTIVE:
        return original(*args, **kwargs)
    started = time.perf_counter()
    with _hook_enabled():
        result = original(*args, **kwargs)
    _STATS[name + '_calls'] += 1
    _STATS[name + '_s'] += time.perf_counter() - started
    return result


def _mp2_ovov(*args, **kwargs):
    return _mp2_timed('mp2_ovov', _ORIGINAL_MP2_OVOV, *args, **kwargs)


def _mp2_pair(*args, **kwargs):
    return _mp2_timed('mp2_pair', _ORIGINAL_MP2_PAIR, *args, **kwargs)


def _mp2_decompose(*args, **kwargs):
    return _mp2_timed('mp2_decompose', _ORIGINAL_MP2_DECOMPOSE, *args, **kwargs)


def _install_mp2():
    global _ORIGINAL_MP2_OVOV, _ORIGINAL_MP2_PAIR, _ORIGINAL_MP2_DECOMPOSE
    from gpu4pyscf.mp import dfmp2_addons
    if _ORIGINAL_MP2_OVOV is None:
        _ORIGINAL_MP2_OVOV = dfmp2_addons.get_j3c_ovl_gpu_bdiv
        _ORIGINAL_MP2_PAIR = dfmp2_addons.get_dfmp2_energy_pair_intra
        _ORIGINAL_MP2_DECOMPOSE = dfmp2_addons.decompose_j3c_gpu
        dfmp2_addons.get_j3c_ovl_gpu_bdiv = _mp2_ovov
        dfmp2_addons.get_dfmp2_energy_pair_intra = _mp2_pair
        dfmp2_addons.decompose_j3c_gpu = _mp2_decompose


@contextlib.contextmanager
def _hook_enabled():
    names = ('GEMMUL8_NUM_MOD_D_GEMM', 'GEMMUL8_FASTMODE_D_GEMM',
             'GEMMUL8_MEMORY_SAVING', 'GEMMUL8_MAX_WORKSIZE')
    saved = {name: os.environ.get(name) for name in names}
    os.environ['GEMMUL8_NUM_MOD_D_GEMM'] = str(_CONFIG['moduli'])
    os.environ['GEMMUL8_FASTMODE_D_GEMM'] = str(int(_CONFIG['fastmode']))
    os.environ['GEMMUL8_MEMORY_SAVING'] = '1'
    os.environ['GEMMUL8_MAX_WORKSIZE'] = str(int(_CONFIG['workspace_gib'] * 2**30))
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _gemm(a, b, alpha=1.0, beta=0.0, out=None, force=None):
    m, k = a.shape
    n = b.shape[1]
    emulate = (2 * m * n * k >= _CONFIG['min_flops']
               if force is None else force)
    key = f'{m}x{n}x{k}'
    shapes = _STATS['gemm_shapes']
    if key not in shapes:
        shapes[key] = {'emulated': 0, 'native': 0}
    shapes[key]['emulated' if emulate else 'native'] += 1
    _STATS['emulated_gemm_calls' if emulate else 'native_gemm_calls'] += 1
    if emulate:
        with _hook_enabled():
            if beta == 0 and alpha == 1:
                return cp.dot(a, b, out=out)
            tmp = cp.dot(a, b)
    else:
        if beta == 0 and alpha == 1:
            return cp.dot(a, b, out=out)
        tmp = cp.dot(a, b)
    if alpha != 1:
        tmp *= alpha
    if out is None:
        if beta != 0:
            raise ValueError('beta without an output matrix')
        return tmp
    if beta != 0:
        out *= beta
    out += tmp
    return out


def check_memory(mf):
    if not _CONFIG['gradient'] or getattr(mf, 'nao', 0) < 1000:
        return
    cp.get_default_memory_pool().free_all_blocks()
    free, total = cp.cuda.runtime.memGetInfo()
    required = int(3.0 * 2**30) if total >= 10 * 2**30 else int(5.5 * 2**30)
    if free < required:
        raise MemoryError(
            f'insufficient free GPU memory for GEMMul8 with gradient on {mf.nao} AOs: '
            f'{free/2**30:.1f} GiB free, {required/2**30:.1f} GiB required on this card; '
            'set cderi_cache_mib=0 and workspace_gib=0.25, free other GPU memory, '
            'or use plain FP64')


def translate_memory_errors(mf, function):
    try:
        return function()
    except cp.cuda.memory.OutOfMemoryError as exc:
        raise MemoryError(
            f'CUDA out of memory during GEMMul8 with gradient on {mf.nao} AOs; '
            'set cderi_cache_mib=0 and workspace_gib=0.25, free other GPU memory, '
            'or use plain FP64') from exc
    except cp.cuda.runtime.CUDARuntimeError as exc:
        if 'out of memory' not in str(exc).lower():
            raise
        raise MemoryError(
            f'CUDA out of memory during GEMMul8 with gradient on {mf.nao} AOs; '
            'set cderi_cache_mib=0 and workspace_gib=0.25, free other GPU memory, '
            'or use plain FP64') from exc


def gemmul8_kernel(mf, **kwargs):
    """Run every SCF cycle with the GEMMul8 lane and unchanged convergence."""
    global _ACTIVE
    saved_callback = mf.callback
    history = []

    def callback(env):
        history.append({
            'cycle': env['cycle'] + 1, 'e_tot': float(env['e_tot']),
            'delta_e': abs(float(env['e_tot'] - env['last_hf_e'])),
            'norm_gorb': float(env['norm_gorb']),
        })
        if callable(saved_callback):
            saved_callback(env)

    _reset_stats()
    _CDERI_CACHE.clear()
    mf.callback = callback
    mf.gemmul8_history = history
    if _FALLBACK_REASON is None:
        try:
            _verify_hook()
        except GEMMul8Unavailable as exc:
            _set_fallback(str(exc))
    if _FALLBACK_REASON is not None:
        try:
            return mf.kernel(**kwargs)
        finally:
            mf.callback = saved_callback
    check_memory(mf)
    _ACTIVE = True
    try:
        return translate_memory_errors(mf, lambda: mf.kernel(**kwargs))
    finally:
        _ACTIVE = False
        _CDERI_CACHE.clear()
        mf.callback = saved_callback


def gemmul8_mp2_kernel(mp, accuracy_tolerance=None, reference_e_corr=None):
    """Run DF-MP2 with scoped ovov/decomposition/pair GEMMs and an FP64 check."""
    global _ACTIVE
    _reset_stats()
    if _FALLBACK_REASON is None:
        try:
            _verify_hook()
        except GEMMul8Unavailable as exc:
            _set_fallback(str(exc))
    if _FALLBACK_REASON is not None:
        return mp.kernel()
    _ACTIVE = True
    started = time.perf_counter()
    try:
        result = mp.kernel()
    finally:
        _ACTIVE = False
    _STATS['mp2_mixed_s'] = time.perf_counter() - started
    if accuracy_tolerance is None:
        return result
    if reference_e_corr is None:
        started = time.perf_counter()
        reference_e_corr = mp.kernel()[0]
        _STATS['mp2_reference_s'] = time.perf_counter() - started
    error = abs(result[0] - reference_e_corr)
    _STATS['mp2_reference_e_corr'] = reference_e_corr
    _STATS['mp2_abs_error'] = error
    if error > accuracy_tolerance:
        reason = f'MP2 |dE_corr|={error:.3e} Eh exceeds {accuracy_tolerance:.3e} Eh'
        _set_fallback(reason)
        return reference_e_corr, mp.t2
    return result


def _eval_rho_gemm(ao, dm, xctype, hermi=0, buf=None):
    xctype = xctype.upper()
    if xctype in ('LDA', 'HF'):
        nao, ngrids = ao.shape
    else:
        nao, ngrids = ao[0].shape
    dm = cp.asarray(dm)
    if buf is not None:
        buf = cp.ndarray((nao, ngrids), dtype=dm.dtype, memptr=buf.data)
    if xctype in ('LDA', 'HF'):
        c0 = _gemm(dm, ao, out=buf)
        return numint._contract_rho(c0, ao)
    if xctype not in ('GGA', 'NLC'):
        raise NotImplementedError('The GEMMul8 grid lane supports only LDA/GGA')
    rho = cp.empty((4, ngrids))
    c0 = _gemm(dm, ao[0], out=buf)
    rho[0] = numint._contract_rho(c0, ao[0])
    for i in range(1, 4):
        numint._contract_rho(c0, ao[i], rho=rho[i])
    if hermi:
        rho[1:4] *= 2
    else:
        c0 = _gemm(dm.T, ao[0], out=c0)
        for i in range(1, 4):
            rho[i] += numint._contract_rho(ao[i], c0)
    return rho


def _eval_rho2_gemm(ao, cpos, xctype, buf=None):
    xctype = xctype.upper()
    if xctype in ('LDA', 'HF'):
        nvar = 1
        ngrids = ao.shape[1]
        rho = cp.empty(ngrids)
    elif xctype in ('GGA', 'NLC'):
        nvar = 2
        ngrids = ao[0].shape[1]
        rho = cp.empty((4, ngrids))
    else:
        raise NotImplementedError('The GEMMul8 grid lane supports only LDA/GGA')
    nmo = cpos.shape[1]
    buf = numint.ndarray((nvar, nmo, ngrids), dtype=cpos.dtype, buffer=buf)
    if xctype in ('LDA', 'HF'):
        c0 = _gemm(cpos.T, ao, out=buf[0])
        numint._contract_rho(c0, c0, rho=rho)
    else:
        c0 = _gemm(cpos.T, ao[0], out=buf[0])
        numint._contract_rho(c0, c0, rho=rho[0])
        for i in range(1, 4):
            c1 = _gemm(cpos.T, ao[i], out=buf[1])
            numint._contract_rho(c0, c1, rho=rho[i])
        rho[1:] *= 2
    return rho


def _eval_grid_ao(ni, sorted_mol, coords, deriv, screening_info, pad):
    ao = numint.eval_ao(
        sorted_mol, coords, deriv, screening_info=screening_info,
        gdftopt=ni.gdftopt, transpose=False)
    if pad > 0:
        if deriv == 0:
            ao[-pad:, :] = 0
        else:
            ao[:, -pad:, :] = 0
    _STATS['ao_evaluations'] += 1
    return ao


def _cached_grid_blocks(ni, sorted_mol, grids, deriv, grid_range, blocks):
    grid_start, grid_end = grid_range
    block_start = grid_start // numint.MIN_BLK_SIZE
    block_end = (grid_end + numint.MIN_BLK_SIZE - 1) // numint.MIN_BLK_SIZE
    non0ao_idx = grids.get_non0ao_idx(ni.gdftopt)
    cache_limit = int(_CONFIG['ao_cache_mib'] * 2**20)
    cache_used = 0
    for block_id in range(block_start, block_end):
        pad, idx, non0shl_idx, ctr_offsets, ao_loc = non0ao_idx[block_id]
        ip0 = block_id * numint.MIN_BLK_SIZE
        ip1 = min(ip0 + numint.MIN_BLK_SIZE, grids.size)
        coords = cp.asarray(grids.coords[ip0:ip1])
        weight = cp.asarray(grids.weights[ip0:ip1])
        screening_info = (len(idx), non0shl_idx, ao_loc, ctr_offsets)
        ao = _eval_grid_ao(ni, sorted_mol, coords, deriv, screening_info, pad)
        cached_ao = None
        if cache_used + ao.nbytes <= cache_limit:
            cache_used += ao.nbytes
            cached_ao = ao
        blocks.append((cached_ao, idx, weight, coords, screening_info, pad))
        yield ao, idx, weight, coords
    _STATS['ao_cache_bytes'] += cache_used


def _cached_block_ao(ni, sorted_mol, block, deriv):
    ao, _, _, coords, screening_info, pad = block
    if ao is not None:
        _STATS['ao_cache_hits'] += 1
        return ao
    return _eval_grid_ao(ni, sorted_mol, coords, deriv, screening_info, pad)


def _nr_rks_task_dispatch(ni, mol, grids, xc_code, dm, mo_coeff, mo_occ,
                          verbose=None, with_lapl=False, device_id=0, hermi=1):
    if not _ACTIVE:
        return _ORIGINAL_NR_RKS_TASK(
            ni, mol, grids, xc_code, dm, mo_coeff, mo_occ, verbose=verbose,
            with_lapl=with_lapl, device_id=device_id, hermi=hermi)
    return _nr_rks_task_gemmul8(
        ni, mol, grids, xc_code, dm, mo_coeff, mo_occ, verbose=verbose,
        with_lapl=with_lapl, device_id=device_id, hermi=hermi)


def _nr_rks_task_gemmul8(ni, mol, grids, xc_code, dm, mo_coeff, mo_occ,
                         verbose=None, with_lapl=False, device_id=0, hermi=1):
    with cp.cuda.Device(device_id):
        if isinstance(dm, cp.ndarray):
            assert dm.ndim == 2
            dm = cp.asarray(dm)
        if mo_coeff is not None:
            mo_coeff = cp.asarray(mo_coeff)
        if mo_occ is not None:
            mo_occ = cp.asarray(mo_occ)
        assert isinstance(verbose, int)
        log = logger.new_logger(mol, verbose)
        t0 = log.init_timer()
        xctype = ni._xc_type(xc_code)
        opt = ni.gdftopt
        sorted_mol = opt._sorted_mol
        nao = sorted_mol.nao
        ao_deriv = 0 if xctype in ('LDA', 'HF') else 1
        grid_start, grid_end = numint.gen_grid_range(grids.coords.shape[0], device_id)
        ngrids_local = grid_end - grid_start
        if ngrids_local <= 0:
            return cp.zeros((nao, nao)), 0, 0
        if xctype == 'LDA':
            rho_tot = cp.empty((1, ngrids_local))
        elif xctype == 'GGA':
            rho_tot = cp.empty((4, ngrids_local))
        else:
            raise NotImplementedError('The GEMMul8 grid lane supports only LDA/GGA')

        if mo_coeff is None:
            buf = cp.empty(numint.MIN_BLK_SIZE * nao)
            dm_mask_buf = cp.empty(nao * nao)
        else:
            mo_coeff = cp.asarray(mo_coeff[:, mo_occ > 0], order='C')
            mo_coeff *= mo_occ[mo_occ > 0]**.5
            nocc = mo_coeff.shape[1]
            mo_buf = cp.empty(nao*nocc)
            buf = cp.empty(numint.MIN_BLK_SIZE * max(2*nocc, nao))

        cached_blocks = None
        if _CONFIG['ao_cache_mib'] > 0:
            cached_blocks = []
            first_blocks = _cached_grid_blocks(
                ni, sorted_mol, grids, ao_deriv, (grid_start, grid_end),
                cached_blocks)
        else:
            first_blocks = ni.block_loop(
                sorted_mol, grids, nao, ao_deriv, max_memory=None,
                grid_range=(grid_start, grid_end))
        p0 = p1 = 0
        for ao_mask, idx, weight, _ in first_blocks:
            p0, p1 = p1, p1 + weight.size
            nao_sub = len(idx)
            if mo_coeff is None:
                dm_mask = dm_mask_buf[:nao_sub**2].reshape(nao_sub, nao_sub)
                dm_mask = numint.take_last2d(dm, idx, out=dm_mask)
                rho_tot[:, p0:p1] = _eval_rho_gemm(
                    ao_mask, dm_mask, xctype, hermi=hermi, buf=buf)
            else:
                assert hermi == 1
                cpos = mo_buf[:nao_sub*nocc].reshape(nao_sub, nocc)
                cpos = cp.take(mo_coeff, idx, axis=0, out=cpos)
                rho_tot[:, p0:p1] = _eval_rho2_gemm(
                    ao_mask, cpos, xctype, buf=buf)
        log.timer_debug1(f'eval rho on Device {device_id}', *t0)
        dm_mask_buf = mo_buf = mo_coeff = None

        weights = cp.asarray(grids.weights[grid_start:grid_end])
        excsum = 0.0
        den = rho_tot[0] * weights
        nelec = float(den.sum())
        if xctype != 'HF':
            exc, vxc = ni.eval_xc_eff(xc_code, rho_tot, deriv=1, xctype=xctype, spin=0)[:2]
            vxc = cp.asarray(vxc, order='C')
            exc = cp.asarray(exc, order='C')
            excsum = float(cp.dot(den, exc).get())
            wv = vxc
            wv *= weights
            if xctype == 'GGA':
                wv[0] *= .5
        exc = den = vxc = rho_tot = weights = None

        vtmp_buf = cp.empty(nao*nao)
        vmat = cp.zeros((nao, nao))
        if cached_blocks is None:
            second_blocks = ni.block_loop(
                sorted_mol, grids, nao, ao_deriv, max_memory=None,
                grid_range=(grid_start, grid_end))
        else:
            second_blocks = (
                (_cached_block_ao(ni, sorted_mol, block, ao_deriv),
                 block[1], block[2], block[3])
                for block in cached_blocks)
        p0 = p1 = 0
        for ao_mask, idx, weight, _ in second_blocks:
            p1 = p0 + weight.size
            nao_sub = len(idx)
            vtmp = cp.ndarray((nao_sub, nao_sub), memptr=vtmp_buf.data)
            if xctype == 'LDA':
                aow = numint._scale_ao(ao_mask, wv[0, p0:p1], out=buf)
                _gemm(ao_mask, aow.T, out=vtmp)
                add_sparse(vmat, vtmp, idx)
            elif xctype == 'GGA':
                aow = numint._scale_ao(ao_mask, wv[:, p0:p1], out=buf)
                _gemm(ao_mask[0], aow.T, out=vtmp)
                add_sparse(vmat, vtmp, idx)
            elif xctype == 'HF':
                pass
            else:
                raise NotImplementedError('The GEMMul8 grid lane supports only LDA/GGA')
            p0 = p1
        log.timer_debug1(f'eval integration on {device_id}', *t0)
    return vmat, nelec, excsum


def _get_jk_dispatch(dfobj, dms, hermi=0, with_j=True, with_k=True,
                     omega=None, lr_factor=None, sr_factor=None):
    if not _ACTIVE or dms.shape[-1] < _CONFIG['jk_min_nao']:
        return _ORIGINAL_GET_JK(
            dfobj, dms, hermi, with_j, with_k, omega=omega,
            lr_factor=lr_factor, sr_factor=sr_factor)
    return _get_jk_gemmul8(
        dfobj, dms, hermi, with_j, with_k, omega=omega,
        lr_factor=lr_factor, sr_factor=sr_factor)


def _k_transform(cderi, factor):
    nL, nao, _ = cderi.shape
    nocc = factor.shape[1]
    if _CONFIG['k_layout'] == 'direct':
        stored = cderi.transpose(1, 2, 0)
        result = cp.empty((nao, nocc, nL))
        for i in range(nao):
            _gemm(factor.T, stored[i], out=result[i],
                  force=_CONFIG['k_direct_emulate'])
        return result
    input_copy = not cderi.flags.c_contiguous
    cderi_c = cp.ascontiguousarray(cderi).reshape(nL * nao, nao)
    transformed = _gemm(cderi_c, factor).reshape(nL, nao, nocc)
    result = cp.ascontiguousarray(transformed.transpose(1, 2, 0))
    _STATS['layout_copies'] += 1 + int(input_copy)
    _STATS['layout_copy_bytes'] += transformed.nbytes
    if input_copy:
        _STATS['layout_copy_bytes'] += cderi.nbytes
    return result


def _persistent_cderi_loop(dfobj, blksize, unpack, omega, lr_factor, sr_factor):
    cache_limit = int(_CONFIG['cderi_cache_mib'] * 2**20)
    for block_index, (cderi, cderi_tril) in enumerate(
            dfobj.loop(blksize=blksize, unpack=unpack)):
        if not unpack or _CONFIG['k_layout'] == 'direct' or cache_limit <= 0:
            yield cderi, cderi_tril
            continue
        key = (dfobj, block_index, omega, lr_factor, sr_factor)
        cached = _CDERI_CACHE.get(key)
        if cached is not None:
            _STATS['persistent_cderi_hits'] += 1
            yield cached, cderi_tril
            continue
        if _STATS['persistent_cderi_bytes'] + cderi.nbytes <= cache_limit:
            cached = cp.ascontiguousarray(cderi)
            _CDERI_CACHE[key] = cached
            _STATS['persistent_cderi_blocks'] += 1
            _STATS['persistent_cderi_bytes'] += cached.nbytes
            _STATS['layout_copies'] += 1
            _STATS['layout_copy_bytes'] += cached.nbytes
            yield cached, cderi_tril
        else:
            yield cderi, cderi_tril


def _k_finish(rhok_l, rhok_r, out):
    n_dm, nao, nocc, nL = rhok_l.shape
    left = rhok_l.reshape(n_dm, nao, nocc * nL)
    right = rhok_r.reshape(n_dm, nao, nocc * nL)
    for i in range(n_dm):
        _gemm(left[i], right[i].T, beta=1, out=out[i])
    return out


def _get_jk_gemmul8(dfobj, dms, hermi=0, with_j=True, with_k=True,
                    omega=None, lr_factor=None, sr_factor=None):
    log = logger.new_logger(dfobj.mol, dfobj.verbose)
    t1 = t0 = log.init_timer()
    if dfobj._cderi is None:
        dfobj.build(omega=omega, lr_factor=lr_factor, sr_factor=sr_factor)
        t1 = log.timer_debug1('init jk', *t0)

    out_cupy = isinstance(dms, cp.ndarray)
    dm_factor_l, dm_factor_r = df_jk.factorize_dm(dms, hermi)
    symmetrize = getattr(dms, 'symmetrize', 0)
    if dm_factor_l.ndim == 4:
        raise NotImplementedError('The GEMMul8 lane currently supports closed-shell RKS')

    if dm_factor_r is None:
        dm_factor_mode = 0
    elif dm_factor_l.ndim == dm_factor_r.ndim:
        dm_factor_mode = 1
    elif dm_factor_l.ndim < dm_factor_r.ndim:
        dm_factor_mode = 2
    else:
        dm_factor_mode = 3

    nao, nocc = dm_factor_l.shape[-2:]
    dms_3d = cp.asarray(dms).reshape(-1, nao, nao)
    n_dm = dms_3d.shape[0]
    if nocc == 0:
        return dms, dms

    if with_j:
        pair_addresses, diags = dfobj._cderi_idx
        rows, cols = divmod(cp.asarray(pair_addresses), nao)
        dm_sparse = dms_3d[:, rows, cols]
        if hermi == 0:
            dm_sparse += dms_3d[:, cols, rows]
        else:
            dm_sparse *= 2
        dm_sparse[:, diags] *= .5

    def proc():
        factor_l = cp.asarray(dm_factor_l, order='A').reshape(1, -1, nao, nocc)
        factor_r = dm_factor_r
        if factor_r is not None:
            factor_r = cp.asarray(factor_r, order='A').reshape(1, -1, nao, nocc)
        vj = vk = None
        if with_j:
            _dm_sparse = cp.asarray(dm_sparse)
            vj = cp.zeros_like(_dm_sparse)
        if _CONFIG['cderi_cache_mib'] > 0:
            blksize = _CONFIG['k_aux_block']
        else:
            blksize = min(dfobj.get_blksize(mem_fraction=0.4), _CONFIG['k_aux_block'])
        if with_k:
            vk = cp.zeros((1, n_dm, nao, nao), dtype=cp.float64)

        for cderi, cderi_tril in _persistent_cderi_loop(
                dfobj, blksize, with_k, omega, lr_factor, sr_factor):
            if with_j:
                auxvec = _gemm(_dm_sparse, cderi_tril.T)
                _gemm(auxvec, cderi_tril, beta=1, out=vj)
            if with_k:
                for i0, i1 in lib.prange(0, n_dm, 1):
                    if dm_factor_mode == 0:
                        rhok = _k_transform(cderi, factor_l[0, i0:i1][0])
                        _k_finish(rhok[None], rhok[None], vk[0, i0:i1])
                    elif dm_factor_mode == 1:
                        rhok = _k_transform(cderi, factor_l[0, i0:i1][0])
                        rhok1 = _k_transform(cderi, factor_r[0, i0:i1][0])
                        _k_finish(rhok[None], rhok1[None], vk[0, i0:i1])
                    elif dm_factor_mode == 2:
                        rhok = _k_transform(cderi, factor_l[0, 0])
                        for j in range(i0, i1):
                            rhok1 = _k_transform(cderi, factor_r[0, j])
                            _k_finish(rhok[None], rhok1[None], vk[0, j:j+1])
                    else:
                        rhok1 = _k_transform(cderi, factor_r[0, 0])
                        for j in range(i0, i1):
                            rhok = _k_transform(cderi, factor_l[0, j])
                            _k_finish(rhok[None], rhok1[None], vk[0, j:j+1])
        return vj, vk

    results = multi_gpu.run(proc, non_blocking=True)
    vj = vk = None
    if with_j:
        vj_sparse = multi_gpu.array_reduce([x[0] for x in results], inplace=True)
        vj = cp.zeros_like(dms_3d)
        vj[:, cols, rows] = vj[:, rows, cols] = vj_sparse
        vj = vj.reshape(dms.shape)
        if not out_cupy:
            vj = vj.get()
    if with_k:
        vk = multi_gpu.array_reduce([x[1] for x in results], inplace=True)
        if symmetrize != 0:
            vk = transpose_sum(vk.reshape(-1, nao, nao), hermi=symmetrize)
        vk = vk.reshape(dms.shape)
        if not out_cupy:
            vk = vk.get()
    log.timer_debug1('vj and vk', *t1)
    return vj, vk


def _install_cderi():
    global _ORIGINAL_CDERI
    if _ORIGINAL_CDERI is None:
        _ORIGINAL_CDERI = df_mod._cholesky_eri
        df_mod._cholesky_eri = _cholesky_eri_dispatch


def _cholesky_eri_dispatch(*args, **kwargs):
    if not _ACTIVE or not _CONFIG['cderi']:
        return _ORIGINAL_CDERI(*args, **kwargs)
    return _cholesky_eri_gemmul8(*args, **kwargs)


def _cholesky_eri_gemmul8(intopt, *, omega=None, lr_factor=None, sr_factor=None,
                          use_gpu_memory=None):
    """GPU4PySCF 1.9.4 CDERI builder with only its three DGEMMs replaced."""
    assert isinstance(intopt, df_mod.int3c2e_bdiv.Int3c2eOpt)
    if intopt._int3c2e_envs is None:
        intopt.build()
    sorted_mol = intopt.mol
    mol = sorted_mol.mol
    log = logger.new_logger(mol)
    auxmol = intopt.auxmol
    naux_sorted = auxmol.nao
    num_devices = multi_gpu.num_devices
    recontract_bas = cp.asnumpy(sorted_mol.recontract_bas)
    needs_recontraction = any(recontract_bas[:, df_mod.int3c2e_bdiv.NCTR_OF] != 1)

    mem_avail = df_mod.get_avail_mem(exclude_memory_pool=True)
    word_avail = mem_avail // 8
    batch_size = int(word_avail * .2) // naux_sorted
    current_device = cp.cuda.device.get_device_id()
    eval_j3c, aux_sorting, ao_pair_offsets, _, clone_context = intopt.int3c2e_evaluator(
        ao_pair_batch_size=batch_size, reorder_aux=True,
        pair_batch_by_l=needs_recontraction, return_clone_context=True,
        omega=omega, lr_factor=lr_factor, sr_factor=sr_factor)
    cderi_batch_size = int(max(ao_pair_offsets[1:] - ao_pair_offsets[:-1]))
    batch_size = cderi_batch_size
    num_batches = len(ao_pair_offsets) - 1

    if needs_recontraction:
        recontract, ao_pair_counts, contracted_ao_pair_counts, pair_addresses = \
                df_mod.int3c2e_bdiv._create_pair_recontractor(sorted_mol, clone_context)
        cderi_offsets = np.append(0, np.cumsum(contracted_ao_pair_counts))
        cderi_batch_size = int(max(contracted_ao_pair_counts))
        cderi_npairs = len(pair_addresses)
        pair_addresses = asarray(pair_addresses)
        rows, cols = divmod(pair_addresses, mol.nao)
        diag_addrs = cp.where(rows == cols)[0]
        cderi_idx = (pair_addresses, diag_addrs)
    else:
        cderi_offsets = ao_pair_offsets
        pair_addresses, diag_addrs = intopt.pair_and_diag_indices()
        cderi_npairs = len(pair_addresses)
        pair_addresses = cp.asarray(pair_addresses, dtype=np.int32)
        cderi_idx = (pair_addresses, diag_addrs)

    aux_coef, tag = df_mod._decompose_j2c(
        auxmol, aux_sorting, omega, lr_factor, sr_factor)
    if num_devices > 1:
        aux_coef = cp.asarray(aux_coef, order='F')
    naux = aux_coef.shape[1]
    naux_per_device = min(naux, (naux + num_devices - 1) // num_devices)

    cp.get_default_memory_pool().free_all_blocks()
    word_avail -= batch_size * naux_sorted
    if needs_recontraction:
        word_avail -= batch_size * naux_per_device

    on_gpu = True
    if use_gpu_memory is False:
        on_gpu = False
    elif cderi_npairs * naux > word_avail * 0.95 * num_devices:
        if use_gpu_memory:
            cderi_size = cderi_npairs * naux / num_devices * 8e-9
            raise MemoryError(f'Not enough GPU memory. cderi size = {cderi_size:.2f} GB')
        on_gpu = False
    log.debug1('mem_avail=%.3f MB on_gpu=%s, nao_pairs=%d, naux_per_device=%d, batch_size=%d, num_batches=%d',
               mem_avail, on_gpu, cderi_npairs, naux_per_device, batch_size, num_batches)

    if not on_gpu:
        cderi_cpu = empty_mapped((naux, cderi_npairs))

        def proc(batch_iter):
            device_id = cp.cuda.device.get_device_id()
            c = cp.asarray(aux_coef)
            _eval_j3c = eval_j3c
            if device_id != current_device:
                _eval_j3c = intopt.int3c2e_evaluator(
                    reorder_aux=True, clone_context=clone_context,
                    omega=omega, lr_factor=lr_factor, sr_factor=sr_factor)[0]
            work = cp.empty(naux_sorted * batch_size)
            work2 = cp.empty(naux * batch_size)
            if needs_recontraction:
                work1 = cp.empty(naux * cderi_batch_size)
            for batch_id in batch_iter:
                log.debug1('processing cderi batch %d', batch_id)
                j3c = _eval_j3c(shl_pair_batch_id=batch_id, out=work)
                cderi_gpu = ndarray((j3c.shape[0], naux), buffer=work2)
                cderi_gpu = _gemm(j3c, c, out=cderi_gpu)
                if needs_recontraction:
                    cderi_gpu = recontract(batch_id, cderi_gpu, out=work1)
                p0, p1 = cderi_offsets[batch_id:batch_id+2]
                err = df_mod.libvhf_rys.transpose_write(
                    ctypes.cast(cp.cuda.get_current_stream().ptr, ctypes.c_void_p),
                    cderi_cpu.ctypes,
                    ctypes.cast(cderi_gpu.data.ptr, ctypes.c_void_p),
                    ctypes.c_int(naux), ctypes.c_int(cderi_npairs),
                    ctypes.c_int(p0), ctypes.c_int(p1))
                if err != 0:
                    raise RuntimeError('transpose_write cderi_cpu failed')

        batch_iter = iter(range(num_batches))
        multi_gpu.run(proc, args=(batch_iter,), non_blocking=True)
        multi_gpu.synchronize()
        cderi = [cderi_cpu[i*naux_per_device:(i+1)*naux_per_device]
                 for i in range(num_devices)]
    else:
        def proc():
            device_id = cp.cuda.device.get_device_id()
            aux0 = naux_per_device * device_id
            aux1 = min(naux, aux0 + naux_per_device)
            c = cp.asarray(aux_coef[:,aux0:aux1])
            _eval_j3c = eval_j3c
            if device_id != current_device:
                _eval_j3c = intopt.int3c2e_evaluator(
                    reorder_aux=True, clone_context=clone_context,
                    omega=omega, lr_factor=lr_factor, sr_factor=sr_factor)[0]
            out = cp.empty((cderi_npairs, aux1-aux0))
            work = cp.empty(naux_sorted * batch_size)
            if needs_recontraction:
                work1 = cp.empty(naux_per_device * batch_size)
            for batch_id in range(num_batches):
                j3c = _eval_j3c(batch_id, out=work)
                p0, p1 = cderi_offsets[batch_id:batch_id+2]
                if needs_recontraction:
                    tmp = ndarray((j3c.shape[0], aux1-aux0), buffer=work1)
                    tmp = _gemm(j3c, c, out=tmp)
                    recontract(batch_id, tmp, out=out[p0:p1])
                else:
                    _gemm(j3c, c, out=out[p0:p1])
            return out.T

        cderi = multi_gpu.run(proc, non_blocking=True)
    return cderi, cderi_idx
