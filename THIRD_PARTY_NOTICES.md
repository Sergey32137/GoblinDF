# Third-party notices

GoblinDF (the `mixedprec` Python package) is distributed under Apache-2.0. Dependencies are installed separately by the installer and retain their own licenses.

| component | license | source |
|---|---|---|
| GEMMul8 | MIT | https://github.com/RIKEN-RCCS/GEMMul8 |
| GPU4PySCF and the GPU4PySCF-libxc wheel | Apache-2.0 | https://github.com/pyscf/gpu4pyscf |
| libxc, bundled as `libxc.so` in the GPU4PySCF-libxc wheel | MPL-2.0 | https://libxc.gitlab.io/ |
| PySCF and pyscf-dispersion | Apache-2.0 | https://github.com/pyscf/pyscf and https://github.com/pyscf/pyscf-dispersion |
| CuPy | MIT | https://cupy.dev/ |
| cuBLAS | NVIDIA proprietary CUDA license | https://developer.nvidia.com/cublas |
| cuTENSOR | NVIDIA Proprietary Software | https://developer.nvidia.com/cutensor |
| NumPy | BSD-3-Clause with bundled 0BSD, MIT, Zlib, and CC0 components listed in its distribution | https://numpy.org/ |
| SciPy | BSD-3-Clause | https://scipy.org/ |
| NVML-Py | BSD | https://pypi.org/project/nvidia-ml-py/ |
| Python | Python Software Foundation License | https://www.python.org/ |

The release archive does not bundle GEMMul8, GPU4PySCF, PySCF, CuPy, libxc, or NVIDIA libraries. Their source or wheels are fetched during installation.

Benchmark inputs M, B1, and B2 are in-house QM-1/ORCA geometries distributed under the project's Apache-2.0 license. K1b is cluster 1b (`React_PO_IS_3OH_OS`) from Wang et al., JACS 2026, https://doi.org/10.1021/jacs.6c06167, CC BY 4.0. Their FP64 references are included with this package.

The separate published comparison uses geometries, basis files, and TeraChem output data from Wang et al. (2024), archived at https://doi.org/10.5281/zenodo.13328235 under CC BY 4.0. Only cleaned numerical records and gradient arrays needed to reproduce the reported comparison are included; the source XYZ files and TeraChem itself are not included or executed.
