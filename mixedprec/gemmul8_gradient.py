"""GEMM-only gradient adaptations from Apache-2.0 GPU4PySCF 1.9.4."""
import cupy as cp

from gpu4pyscf.df.grad import rhf as df_grad_rhf
from gpu4pyscf.dft import numint
from gpu4pyscf.grad import rhf as rhf_grad
from gpu4pyscf.grad import rks as grad_rks
from gpu4pyscf.lib import logger
from gpu4pyscf.lib.cupy_helper import (
    add_sparse, get_avail_mem, ndarray, take_last2d)

_ORIGINAL_FULL_RESPONSE = None
_ORIGINAL_JK_ENERGY = None


def install():
    global _ORIGINAL_FULL_RESPONSE, _ORIGINAL_JK_ENERGY
    if _ORIGINAL_FULL_RESPONSE is None:
        _ORIGINAL_FULL_RESPONSE = grad_rks.get_exc_full_response
        _ORIGINAL_JK_ENERGY = df_grad_rhf._jk_energy_per_atom
        grad_rks.get_exc_full_response = get_exc_full_response
        df_grad_rhf._jk_energy_per_atom = _jk_energy_per_atom


def _d1_dot(ao1, ao2, alpha=1.0, beta=0.0, transpose=False, out=None):
    from .gemmul8 import _gemm
    ao1 = cp.asarray(ao1)
    ao2 = cp.asarray(ao2)
    if not transpose:
        out = ndarray([3, ao1.shape[1], ao2.shape[1]], buffer=out)
        for i in range(3):
            _gemm(ao1[i], ao2, alpha=alpha, beta=beta, out=out[i])
    else:
        out = ndarray([3, ao2.shape[1], ao1.shape[1]], buffer=out)
        for i in range(3):
            _gemm(ao2.T, ao1[i].T, alpha=alpha, beta=beta, out=out[i])
    return out


def _gga_grad_sum(ao, wv, accumulate=False, buf=None, out=None):
    buf = ndarray((3, ao.shape[1], ao.shape[2]), dtype=ao.dtype, buffer=buf)
    aow = numint._scale_ao(ao[:4], wv[:4], out=buf[0])
    if not accumulate:
        vmat = _d1_dot(ao[1:4], aow.T, out=out)
    else:
        vmat = _d1_dot(ao[1:4], aow.T, beta=1.0, out=out)
    aow = grad_rks._make_dR_dao_w(ao, wv[:4], out=buf)
    return _d1_dot(aow, ao[0].T, beta=1, out=vmat)


def _get_exc_full_response_impl(ni, mol, grids, xc_code, dms, relativity=0, hermi=1,
                                max_memory=2000, verbose=None):
    from .gemmul8 import _eval_rho_gemm
    log = logger.new_logger(mol, verbose)
    t0 = log.init_timer()
    omega = ni.omega
    ni = numint.NumInt()
    ni.omega = omega
    xctype = ni._xc_type(xc_code)
    grids = grids.copy()
    grids.build(sort_grids_of_each_atom=True)
    ngrids = grids.coords.shape[0]
    ni.gdftopt = None
    ni.build(mol, grids.coords)
    opt = ni.gdftopt
    natm = mol.natm
    sorted_mol = opt._sorted_mol
    nao = sorted_mol.nao
    dms = cp.asarray(dms)
    assert dms.ndim == 2
    dms = opt.sort_orbitals(dms, axis=[0, 1])

    de_grid_response_rho = cp.zeros((natm, 3))
    dvmat_orbital_response = cp.zeros((3, nao, nao))
    dm_mask_buf = cp.empty(nao*nao)
    if xctype == 'LDA':
        ao_deriv, ncomp = 0, 1
    elif xctype == 'GGA':
        ao_deriv, ncomp = 1, 4
    else:
        raise NotImplementedError('The GEMMul8 gradient lane supports only LDA/GGA')

    rho = cp.empty([ncomp, ngrids])
    g1 = 0
    for ao, idx, weight, _ in ni.block_loop(sorted_mol, grids, deriv=ao_deriv):
        g0, g1 = g1, g1 + weight.size
        dms_masked = take_last2d(dms, idx, out=dm_mask_buf)
        rho[:, g0:g1] = _eval_rho_gemm(ao, dms_masked, xctype, hermi=1)
    assert g1 == ngrids

    exc, vxc = ni.eval_xc_eff(xc_code, rho, 1, xctype=xctype, spin=0)[:2]
    wv = grids.weights * vxc
    nonzero_weight_mask = cp.abs(grids.weights) > 1e-14
    from gpu4pyscf.hessian.rks import get_dweight_dA
    de_grid_response_weight = cp.zeros((natm, 3))
    dweightdA_right = rho[0] * exc
    del rho

    available_gpu_memory = int(get_avail_mem() * 0.1)
    ao_nbytes_per_grid = ((2*3) * natm) * 8
    ngrids_per_batch = int(available_gpu_memory / ao_nbytes_per_grid)
    if ngrids_per_batch < 16:
        raise MemoryError('Out of GPU memory for XC grid response')
    ngrids_per_batch = (ngrids_per_batch + 15) // 16 * 16
    for g0 in range(0, ngrids, ngrids_per_batch):
        g1 = min(g0 + ngrids_per_batch, ngrids)
        dweight_dA = get_dweight_dA(sorted_mol, grids, (g0, g1))
        de_grid_response_weight += cp.einsum(
            'Adg->Ad', dweight_dA * dweightdA_right[g0:g1])
    del dweight_dA, dweightdA_right, exc

    g0 = 0
    for ao, idx, weight, _ in ni.block_loop(
            sorted_mol, grids, nao, ao_deriv + 1):
        g1 = g0 + weight.shape[0]
        ao = ao[:, :, nonzero_weight_mask[g0:g1]]
        if ao.size == 0:
            g0 = g1
            continue
        dms_masked = take_last2d(dms, idx, out=dm_mask_buf)
        i_atom = int(grids.atm_idx[g0])
        assert cp.max(cp.abs(grids.atm_idx[g0:g1] - i_atom)) == 0
        split_wv = cp.ascontiguousarray(
            wv[:, g0:g1][:, nonzero_weight_mask[g0:g1]])
        split_wv[0] *= .5
        if xctype == 'LDA':
            aow = numint._scale_ao(ao[0], split_wv[0])
            vtmp = _d1_dot(ao[1:4], aow.T)
        else:
            vtmp = _gga_grad_sum(ao, split_wv[:4])
        add_sparse(dvmat_orbital_response, vtmp, idx)
        de_grid_response_rho[i_atom] += cp.einsum(
            'xij,ji->x', vtmp, dms_masked) * 2
        g0 = g1
    assert g1 == ngrids

    excsum = (de_grid_response_weight + de_grid_response_rho).get()
    excsum -= rhf_grad.contract_h1e_dm(
        opt._sorted_mol, dvmat_orbital_response, dms, hermi=1)
    log.timer_debug1('rks grad vxc full response', *t0)
    return excsum, 0


def get_exc_full_response(ni, mol, grids, xc_code, dms, relativity=0, hermi=1,
                          max_memory=2000, verbose=None):
    from .gemmul8 import check_memory, translate_memory_errors
    check_memory(mol)
    return translate_memory_errors(
        mol, lambda: _get_exc_full_response_impl(
            ni, mol, grids, xc_code, dms, relativity, hermi, max_memory, verbose))


def _df_contract(pattern, a, b, alpha=1.0, beta=0.0, out=None):
    from .gemmul8 import _gemm

    def product(left, right, output):
        if output.flags.c_contiguous:
            return _gemm(left, right, alpha=alpha, beta=beta, out=output)
        tmp = _gemm(left, right, alpha=alpha)
        if beta == 0:
            output[:] = tmp
        else:
            output *= beta
            output += tmp
        return output

    if pattern == 'pqr,pi->iqr':
        for r in range(a.shape[2]):
            product(b.T, a[:, :, r], out[:, :, r])
    elif pattern == 'iqr,qj->rij':
        for r in range(a.shape[2]):
            product(a[:, :, r], b, out[r])
    elif pattern == 'uv,up->vp':
        product(a.T, b, out)
    elif pattern == 'uv,vp->up':
        product(a, b, out)
    elif pattern == 'rji,qj->iqr':
        for r in range(a.shape[0]):
            product(a[r].T, b.T, out[:, :, r])
    elif pattern == 'iqr,pi->pqr':
        for r in range(a.shape[2]):
            product(b, a[:, :, r], out[:, :, r])
    elif pattern == 'rij,sij->rs':
        out = _gemm(a.reshape(a.shape[0], -1), b.reshape(b.shape[0], -1).T,
                    alpha=alpha, beta=beta, out=out)
    elif pattern == 'rij,sji->rs':
        bt = cp.ascontiguousarray(b.transpose(0, 2, 1)).reshape(b.shape[0], -1)
        out = _gemm(a.reshape(a.shape[0], -1), bt.T,
                    alpha=alpha, beta=beta, out=out)
    else:
        raise NotImplementedError(f'Unrouted DF gradient contraction: {pattern}')
    return out


def _jk_energy_per_atom(*args, **kwargs):
    from .gemmul8 import _gemm
    original_contract = df_grad_rhf.contract
    original_dot = cp.ndarray.dot
    in_gemm = False

    def dot(a, b, out=None):
        nonlocal in_gemm
        if in_gemm or a.ndim != 2 or b.ndim != 2:
            return original_dot(a, b, out=out)
        in_gemm = True
        try:
            return _gemm(a, b, out=out)
        finally:
            in_gemm = False

    df_grad_rhf.contract = _df_contract
    cp.ndarray.dot = dot
    try:
        from .gemmul8 import translate_memory_errors
        return translate_memory_errors(
            getattr(args[0], 'mol', args[0]),
            lambda: _ORIGINAL_JK_ENERGY(*args, **kwargs))
    finally:
        df_grad_rhf.contract = original_contract
        cp.ndarray.dot = original_dot
