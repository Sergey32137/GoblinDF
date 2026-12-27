"""Dynamic FP32/FP64 DF-RKS without modifying GPU4PySCF package files.

The FP32 contraction paths are adapted from GPU4PySCF 1.9.4 and the Apache-2.0
z5476t4508/gpu4pyscf-mixedprec mixed-precision-hf branch. Only closed-shell
RKS with LDA/GGA functionals is supported by the FP32 grid lane.
"""

import cupy as cp
import numpy as np
from pyscf import lib

import gpu4pyscf
from gpu4pyscf.df import df_jk
from gpu4pyscf.dft import numint
from gpu4pyscf.lib import logger, multi_gpu
from gpu4pyscf.lib.cupy_helper import (
    add_sparse, contract, get_avail_mem, ndarray, transpose_sum)

_PRECISION = 'fp64'
_ORIGINAL_GET_JK = None
_ORIGINAL_NR_RKS_TASK = None


def get_precision():
    return _PRECISION


def _set_precision(mode):
    global _PRECISION
    assert mode in ('fp32', 'fp64')
    _PRECISION = mode


def install():
    """Install the two import-time hooks; FP64 calls retain upstream code."""
    global _ORIGINAL_GET_JK, _ORIGINAL_NR_RKS_TASK
    if gpu4pyscf.__version__ != '1.9.4':
        raise RuntimeError(
            f'This stage-1 module was validated only for GPU4PySCF 1.9.4, '
            f'not {gpu4pyscf.__version__}')
    if _ORIGINAL_GET_JK is None:
        _ORIGINAL_GET_JK = df_jk.get_jk
        _ORIGINAL_NR_RKS_TASK = numint._nr_rks_task
        df_jk.get_jk = _get_jk_dispatch
        numint._nr_rks_task = _nr_rks_task_dispatch


def dynamic_kernel(mf, switch_tol=1e-4, chaos_after=10, chaos_tol=1e-2,
                   chaos_streak_limit=3, **kwargs):
    """Run FP32 early cycles and switch once to an ordinary FP64 SCF tail."""
    install()
    saved_mode = get_precision()
    saved_callback = mf.callback
    stats = {
        'switch_tol': switch_tol, 'chaos_after': chaos_after,
        'chaos_tol': chaos_tol, 'chaos_streak_limit': chaos_streak_limit,
        'n_fp32': 0, 'n_fp64': 0, 'switch_cycle': None,
        'switch_reason': None, 'history': [],
    }
    chaos_streak = 0
    _set_precision('fp32')

    def callback(env):
        nonlocal chaos_streak
        cycle = env['cycle'] + 1
        mode = get_precision()
        e_diff = abs(env['e_tot'] - env['last_hf_e'])
        stats['n_' + mode] += 1
        stats['history'].append({
            'cycle': cycle, 'mode': mode, 'e_tot': float(env['e_tot']),
            'delta_e': float(e_diff),
            'norm_gorb': float(env['norm_gorb']),
        })
        if callable(saved_callback):
            saved_callback(env)
        if mode == 'fp32':
            if e_diff < switch_tol:
                stats['switch_cycle'] = cycle
                stats['switch_reason'] = 'delta_e'
                _set_precision('fp64')
            else:
                chaos_streak = chaos_streak + 1 if (
                    cycle > chaos_after and e_diff > chaos_tol) else 0
                if chaos_streak >= chaos_streak_limit:
                    stats['switch_cycle'] = cycle
                    stats['switch_reason'] = 'divergence_guard'
                    _set_precision('fp64')

    mf.callback = callback
    mf.dynamic_precision = stats
    try:
        energy = mf.kernel(**kwargs)
        if mf.converged and stats['n_fp64'] == 0:
            raise RuntimeError('SCF converged before an FP64 tail iteration')
        return energy
    finally:
        _set_precision(saved_mode)
        mf.callback = saved_callback


def _cast_cderi(cderi):
    base = cderi.base
    if (cderi.ndim == 3 and cderi.strides[0] == cderi.itemsize
            and base is not None and base.ndim == 3
            and base.flags['C_CONTIGUOUS']
            and base.shape[2] == cderi.shape[0]
            and base.shape[:2] == cderi.shape[1:]):
        return base.astype(cp.float32).transpose(2, 0, 1)
    return cderi.astype(cp.float32)


def _get_jk_dispatch(dfobj, dms, hermi=0, with_j=True, with_k=True,
                     omega=None, lr_factor=None, sr_factor=None):
    if get_precision() == 'fp64':
        return _ORIGINAL_GET_JK(
            dfobj, dms, hermi, with_j, with_k, omega=omega,
            lr_factor=lr_factor, sr_factor=sr_factor)
    return _get_jk_fp32(
        dfobj, dms, hermi, with_j, with_k, omega=omega,
        lr_factor=lr_factor, sr_factor=sr_factor)


def _get_jk_fp32(dfobj, dms, hermi=0, with_j=True, with_k=True,
                 omega=None, lr_factor=None, sr_factor=None):
    log = logger.new_logger(dfobj.mol, dfobj.verbose)
    t1 = t0 = log.init_timer()
    if dfobj._cderi is None:
        dfobj.build(omega=omega, lr_factor=lr_factor, sr_factor=sr_factor)
        t1 = log.timer_debug1('init jk', *t0)

    out_cupy = isinstance(dms, cp.ndarray)
    dm_factor_l, dm_factor_r = df_jk.factorize_dm(dms, hermi)
    symmetrize = getattr(dms, 'symmetrize', 0)
    nspin = 1
    if dm_factor_l.ndim == 4:
        assert dms.ndim == 4
        nspin = 2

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
    n_dm = dms_3d.shape[0] // nspin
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
        factor_l = cp.asarray(
            dm_factor_l, order='A').reshape(nspin, -1, nao, nocc).astype(cp.float32)
        factor_r = dm_factor_r
        if factor_r is not None:
            factor_r = cp.asarray(
                factor_r, order='A').reshape(nspin, -1, nao, nocc).astype(cp.float32)

        vj = vk = None
        if with_j:
            _dm_sparse = cp.asarray(dm_sparse).astype(cp.float32)
            vj = cp.zeros_like(_dm_sparse)

        blksize = dfobj.get_blksize(mem_fraction=0.4)
        if with_k:
            vk = cp.zeros((nspin, n_dm, nao, nao), dtype=cp.float32)
            mem_avail = get_avail_mem(exclude_memory_pool=True)
            dm_batch_size = int(mem_avail * .6 / (blksize * nao * nocc * 8))
            if dm_factor_mode == 1:
                dm_batch_size //= 2
            dm_batch_size = min(dm_batch_size * 2, n_dm)
            assert dm_batch_size > 0

            if dm_factor_mode == 0:
                buf = cp.empty(
                    (dm_batch_size, blksize * nao * nocc), dtype=cp.float32)
            elif dm_factor_mode == 1:
                buf = cp.empty(
                    (2 * dm_batch_size, blksize * nao * nocc), dtype=cp.float32)
            else:
                buf = cp.empty(
                    (dm_batch_size + 1, blksize * nao * nocc), dtype=cp.float32)
                buf1 = buf[-1]

        for cderi, cderi_tril in dfobj.loop(blksize=blksize, unpack=with_k):
            if with_j:
                cderi_tril = _cast_cderi(cderi_tril)
                auxvec = contract('np,Lp->nL', _dm_sparse, cderi_tril)
                contract('nL,Lp->np', auxvec, cderi_tril, beta=1, out=vj)
            if with_k:
                cderi = _cast_cderi(cderi)
                nL = len(cderi)
                for s in range(nspin):
                    if dm_factor_mode == 0:
                        for i0, i1 in lib.prange(0, n_dm, dm_batch_size):
                            rhok = ndarray(
                                (i1-i0, nao, nocc, nL), dtype=cp.float32, buffer=buf)
                            contract('Lij,njk->nikL', cderi, factor_l[s, i0:i1], out=rhok)
                            contract('nikL,njkL->nij', rhok, rhok, beta=1,
                                     out=vk[s, i0:i1])
                    elif dm_factor_mode == 1:
                        for i0, i1 in lib.prange(0, n_dm, dm_batch_size):
                            rhok, rhok1 = ndarray(
                                (2, i1-i0, nao, nocc, nL), dtype=cp.float32, buffer=buf)
                            contract('Lij,njk->nikL', cderi, factor_l[s, i0:i1], out=rhok)
                            contract('Lij,njk->nikL', cderi, factor_r[s, i0:i1], out=rhok1)
                            contract('nikL,njkL->nij', rhok, rhok1, beta=1,
                                     out=vk[s, i0:i1])
                    elif dm_factor_mode == 2:
                        rhok = ndarray((nao, nocc, nL), dtype=cp.float32, buffer=buf1)
                        contract('Lij,jk->ikL', cderi, factor_l[s, 0], out=rhok)
                        for i0, i1 in lib.prange(0, n_dm, dm_batch_size):
                            rhok1 = ndarray(
                                (i1-i0, nao, nocc, nL), dtype=cp.float32, buffer=buf)
                            contract('Lij,njk->nikL', cderi, factor_r[s, i0:i1], out=rhok1)
                            contract('ikL,njkL->nij', rhok, rhok1, beta=1,
                                     out=vk[s, i0:i1])
                    else:
                        rhok1 = ndarray((nao, nocc, nL), dtype=cp.float32, buffer=buf1)
                        contract('Lij,jk->ikL', cderi, factor_r[s, 0], out=rhok1)
                        for i0, i1 in lib.prange(0, n_dm, dm_batch_size):
                            rhok = ndarray(
                                (i1-i0, nao, nocc, nL), dtype=cp.float32, buffer=buf)
                            contract('Lij,njk->nikL', cderi, factor_l[s, i0:i1], out=rhok)
                            contract('nikL,jkL->nij', rhok, rhok1, beta=1,
                                     out=vk[s, i0:i1])
                rhok1 = rhok = None
        return vj, vk

    results = multi_gpu.run(proc, non_blocking=True)
    vj = vk = None
    if with_j:
        vj_sparse = multi_gpu.array_reduce(
            [x[0] for x in results], inplace=True).astype(cp.float64)
        vj = cp.zeros_like(dms_3d)
        vj[:, cols, rows] = vj[:, rows, cols] = vj_sparse
        vj = vj.reshape(dms.shape)
        if not out_cupy:
            vj = vj.get()
    if with_k:
        vk = multi_gpu.array_reduce(
            [x[1] for x in results], inplace=True).astype(cp.float64)
        if symmetrize != 0:
            vk = transpose_sum(vk.reshape(-1, nao, nao), hermi=symmetrize)
        vk = vk.reshape(dms.shape)
        if not out_cupy:
            vk = vk.get()
    log.timer_debug1('vj and vk', *t1)
    return vj, vk


def _dot_to_fp64(a, b, out):
    return cp.dot(a, b, out=out).astype(cp.float64)


def _eval_rho_fp32(ao, dm, xctype, hermi=0):
    xctype = xctype.upper()
    ao = ao.astype(cp.float32)
    dm = cp.asarray(dm, dtype=cp.float32)
    if xctype in ('LDA', 'HF'):
        rho = cp.empty(ao.shape[1], dtype=cp.float64)
        c0 = _dot_to_fp64(dm, ao, None)
        numint._contract_rho(c0, ao.astype(cp.float64), rho=rho)
        return rho
    if xctype not in ('GGA', 'NLC'):
        raise NotImplementedError('FP32 density evaluation supports only LDA/GGA')
    rho = cp.empty((4, ao[0].shape[1]), dtype=cp.float64)
    ao64 = ao.astype(cp.float64)
    c0 = _dot_to_fp64(dm, ao[0], None)
    numint._contract_rho(c0, ao64[0], rho=rho[0])
    for i in range(1, 4):
        numint._contract_rho(c0, ao64[i], rho=rho[i])
    if hermi:
        rho[1:4] *= 2
    else:
        c0 = _dot_to_fp64(dm.T, ao[0], None)
        for i in range(1, 4):
            rho[i] += numint._contract_rho(ao64[i], c0)
    return rho


def _eval_rho2_fp32(ao, cpos, xctype):
    xctype = xctype.upper()
    if xctype not in ('LDA', 'HF', 'GGA', 'NLC'):
        raise NotImplementedError('FP32 density evaluation supports only LDA/GGA')
    ao32 = ao.astype(cp.float32)
    cpos32 = cpos.astype(cp.float32)
    nmo = cpos.shape[1]
    if xctype in ('LDA', 'HF'):
        ngrids = ao.shape[1]
        nvar = 1
        rho = cp.empty(ngrids, dtype=cp.float64)
    else:
        ngrids = ao[0].shape[1]
        nvar = 2
        rho = cp.empty((4, ngrids), dtype=cp.float64)
    buf = ndarray((nvar, nmo, ngrids), dtype=cp.float32)

    if xctype in ('LDA', 'HF'):
        c0 = _dot_to_fp64(cpos32.T, ao32, buf[0])
        numint._contract_rho(c0, c0, rho=rho)
    else:
        c0 = _dot_to_fp64(cpos32.T, ao32[0], buf[0])
        numint._contract_rho(c0, c0, rho=rho[0])
        for i in range(1, 4):
            c1 = _dot_to_fp64(cpos32.T, ao32[i], buf[1])
            numint._contract_rho(c0, c1, rho=rho[i])
        rho[1:] *= 2
    return rho


def _scale_ao_fp32(ao, wv):
    wv = cp.asarray(wv, dtype=cp.float32, order='C')
    if wv.ndim == 1:
        return cp.multiply(ao, wv)
    return contract('nip,np->ip', ao, wv)


def _nr_rks_task_dispatch(ni, mol, grids, xc_code, dm, mo_coeff, mo_occ,
                          verbose=None, with_lapl=False, device_id=0, hermi=1):
    if get_precision() == 'fp64':
        return _ORIGINAL_NR_RKS_TASK(
            ni, mol, grids, xc_code, dm, mo_coeff, mo_occ, verbose=verbose,
            with_lapl=with_lapl, device_id=device_id, hermi=hermi)
    return _nr_rks_task_fp32(
        ni, mol, grids, xc_code, dm, mo_coeff, mo_occ, verbose=verbose,
        with_lapl=with_lapl, device_id=device_id, hermi=hermi)


def _nr_rks_task_fp32(ni, mol, grids, xc_code, dm, mo_coeff, mo_occ,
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
        if xctype not in ('LDA', 'HF', 'GGA'):
            raise NotImplementedError('The FP32 grid lane supports only LDA/GGA')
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
            rho_tot = cp.empty((5, ngrids_local))

        if mo_coeff is None:
            dm_mask_buf = cp.empty(nao * nao)
        else:
            mo_coeff = cp.asarray(mo_coeff[:, mo_occ > 0], order='C')
            mo_coeff *= mo_occ[mo_occ > 0]**.5
            nocc = mo_coeff.shape[1]
            mo_buf = cp.empty(nao * nocc)

        p0 = p1 = 0
        for ao_mask, idx, weight, _ in ni.block_loop(
                sorted_mol, grids, nao, ao_deriv, max_memory=None,
                grid_range=(grid_start, grid_end)):
            p0, p1 = p1, p1 + weight.size
            nao_sub = len(idx)
            if mo_coeff is None:
                dm_mask = dm_mask_buf[:nao_sub**2].reshape(nao_sub, nao_sub)
                dm_mask = numint.take_last2d(dm, idx, out=dm_mask)
                rho_tot[:, p0:p1] = _eval_rho_fp32(
                    ao_mask, dm_mask, xctype, hermi=hermi)
            else:
                assert hermi == 1
                cpos = mo_buf[:nao_sub*nocc].reshape(nao_sub, nocc)
                cpos = cp.take(mo_coeff, idx, axis=0, out=cpos)
                rho_tot[:, p0:p1] = _eval_rho2_fp32(ao_mask, cpos, xctype)
        log.timer_debug1(f'eval rho on Device {device_id}', *t0)
        dm_mask_buf = mo_buf = mo_coeff = None

        weights = cp.asarray(grids.weights[grid_start:grid_end])
        excsum = 0.0
        den = rho_tot[0] * weights
        nelec = float(den.sum())
        if xctype != 'HF':
            exc, vxc = ni.eval_xc_eff(
                xc_code, rho_tot, deriv=1, xctype=xctype, spin=0)[:2]
            vxc = cp.asarray(vxc, order='C')
            exc = cp.asarray(exc, order='C')
            excsum = float(cp.dot(den, exc).get())
            wv = vxc
            wv *= weights
            if xctype == 'GGA':
                wv[0] *= .5
        exc = den = vxc = rho_tot = weights = None

        vtmp_buf = cp.empty(nao * nao, dtype=cp.float32)
        vmat = cp.zeros((nao, nao))
        p0 = p1 = 0
        for ao_mask, idx, weight, _ in ni.block_loop(
                sorted_mol, grids, nao, ao_deriv, max_memory=None,
                grid_range=(grid_start, grid_end)):
            p1 = p0 + weight.size
            nao_sub = len(idx)
            ao_mask = ao_mask.astype(cp.float32)
            vtmp = cp.ndarray((nao_sub, nao_sub), dtype=cp.float32,
                              memptr=vtmp_buf.data)
            if xctype == 'LDA':
                aow = _scale_ao_fp32(ao_mask, wv[0, p0:p1])
                vtmp = ao_mask.dot(aow.T, out=vtmp).astype(cp.float64)
                add_sparse(vmat, vtmp, idx)
            elif xctype == 'GGA':
                aow = _scale_ao_fp32(ao_mask, wv[:, p0:p1])
                vtmp = ao_mask[0].dot(aow.T, out=vtmp).astype(cp.float64)
                add_sparse(vmat, vtmp, idx)
            elif xctype == 'HF':
                pass
            else:
                raise NotImplementedError('The FP32 grid lane supports only LDA/GGA')
            p0 = p1
        log.timer_debug1(f'eval integration on {device_id}', *t0)
    return vmat, nelec, excsum
