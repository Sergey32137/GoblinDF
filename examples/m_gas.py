from pathlib import Path

from pyscf import gto
from gpu4pyscf import dft

from mixedprec import gemmul8


root = Path(__file__).resolve().parent.parent
lines = (root/'ref'/'geom'/'M.xyz').read_text().splitlines()
count = int(lines[0])
atoms = [(fields[0], [float(value) for value in fields[1:4]])
         for fields in (line.split() for line in lines[2:2+count])]
mol = gto.M(atom=atoms, unit='Angstrom', basis='6-31+g(d,p)',
            charge=0, spin=0, cart=False, verbose=0)

gemmul8.install(cderi=True, gradient=True, cderi_cache_mib=1280)
mf = dft.RKS(mol, xc='HYB_GGA_XC_WB97X_D3').density_fit(
    auxbasis='def2-universal-jkfit')
mf.grids.atom_grid = (99, 590)
mf.conv_tol = 1e-8
mf.max_cycle = 100
energy = gemmul8.gemmul8_kernel(mf)
grad_object = mf.nuc_grad_method()
grad_object.grid_response = True
gradient = grad_object.kernel()
print(f'SCF energy without dispersion: {energy:.13f} Eh')
print(f'Gradient shape: {gradient.shape}; converged: {mf.converged}')
print(gemmul8.get_stats())
