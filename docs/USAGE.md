# GoblinDF usage

The `mixedprec` Python package accelerates selected FP64 matrix products in closed-shell density-fitted RKS calculations with GPU4PySCF 1.9.4. GEMMul8 emulates those products with INT8 matrix engines; integral evaluation, XC, PCM/SMD, convergence, and unsupported operations remain in their original implementation. GPU4PySCF and PySCF source files are not edited.

The measured K1b energy-plus-gradient gain on an RTX 4060 Ti is **2.119× in gas** and **1.945× with SMD**. Small molecules gain less. A DGEMM benchmark is not an application benchmark: layout copies, integral kernels, diagonalization, solvation, and other non-GEMM work remain in the measured path. See [BENCHMARKS.md](BENCHMARKS.md) for every FP64 reference and the unsuccessful/memory-limited cases.

Drunk Goblin Labs. License: Apache-2.0.

## Supported scope

Validated:

- Linux on x86-64, one NVIDIA GPU with compute capability 7.5 or newer;
- closed-shell RKS with LDA/GGA functionals, including the tested hybrids;
- spherical basis functions (`cart=False`) and DF `def2-universal-jkfit` in the eight-case acceptance suite;
- gas and SMD energies and full-response XC gradients;
- CDERI transformation, GEMM-shaped DF J/K gradient contractions, bounded CDERI caching, and the scoped DF-MP2 contractions;
- explicit plain-FP64 fallback when GEMMul8, a suitable GPU, CUDA 12.9+, or active preloading is unavailable.

Windows and WSL are not supported in V1. The known WSL2 failure is documented in [WINDOWS.md](WINDOWS.md).

Not supported or not validated: UKS, MGGA, NLC, multi-GPU, other GPU4PySCF versions, batched cuBLAS or cuTENSOR interception, and a speedup on every molecule. Small GEMMs use native FP64 below 50 million FLOP. The Cartesian def2-TZVP acceptance path produced a 0.31 Eh error and is unsupported. The separate published comparison used Cartesian cc-pVDZ and was checked against direct FP64; see the DF-error table in `BENCHMARKS.md`.

## Test molecules

All four geometries are included in `ref/geom/`.

| name | system | atoms | charge | source and licence |
|---|---|---:|---:|---|
| M | MB_2D_p1090_p2300, C4H8N3O3P | 19 | 0 | In-house QM-1/ORCA `job.engrad` geometry; distributed with GoblinDF under Apache-2.0 |
| B1 | BR_2D_p1a060_p1b030, C5H10N3O6P2 | 26 | −1 | In-house QM-1 reference geometry; distributed with GoblinDF under Apache-2.0 |
| B2 | BR_2D_p1a060_p1b060, C5H10N3O6P2 | 26 | −1 | In-house QM-1 reference geometry; distributed with GoblinDF under Apache-2.0 |
| K1b | `React_PO_IS_3OH_OS`, cluster 1b, C9H27MgN3O14P2 | 56 | 0 | Wang et al., JACS 2026, [doi:10.1021/jacs.6c06167](https://doi.org/10.1021/jacs.6c06167), supporting information; CC BY 4.0 |

## Installation

Prerequisites: Linux, micromamba at `~/.local/bin/micromamba`, git, an NVIDIA driver, and one supported GPU. Tested with Linux driver **595.112.07**; older drivers were not tested. The installer and check command reject WSL before starting a calculation. To install micromamba if it is absent:

```bash
mkdir -p ~/.local/bin && cd ~/.local
curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj bin/micromamba
```

From the extracted release archive:

```bash
bash scripts/install.sh
eval "$(~/.local/bin/micromamba shell hook -s bash)"
micromamba activate mixedprec
mixedprec-check
```

The installer creates a new environment, installs pinned wheels, checks out the pinned GEMMul8 commit, builds its INT8 GEMM operation for the detected architecture, and writes launchers. `MIXPREC_ENV_NAME`, `MIXPREC_GEMMUL8_HOME`, `MIXPREC_BUILD_JOBS`, and `GPU_ARCH` override defaults. A successful check ends with `works, answer agrees with FP64`; any failed check returns a non-zero status.

The commands `goblindf-check`, `goblindf-test`, and `goblindf-table` are synonyms for `mixedprec-check`, `mixedprec-test`, and `mixedprec-table`. The Python package, environment, and variables retain the names `mixedprec` and `MIXPREC_*`.

Only this environment was clean-install tested:

| component | tested version |
|---|---|
| distribution | Ubuntu 26.04.1 LTS |
| tested Linux driver | 595.112.07; older drivers were not tested |
| development GPU | RTX 4060 Ti, 8 GiB |
| CUDA requirement / validated runtime / nvcc | 12.9+ / 13.50 / 13.2 |
| GEMMul8 | `a94ac1c3d3b0d0e03d9613be2689a93a4c8c9239` |
| GPU4PySCF / GPU4PySCF-libxc | 1.9.4 / 0.9.0, CUDA-13 wheels |
| PySCF / pyscf-dispersion | 2.15.1 / 1.7.0 |
| CuPy / cuTENSOR | 14.3.0 / 2.9.0 |
| NumPy / SciPy | 2.4.6 / 1.17.1 |
| NVML-Py | 13.620.70 |

No other distribution, driver, or CUDA combination is claimed as tested. Existing benchmark records from RTX 3080 Ti and RTX 3090 cards are reported in `BENCHMARKS.md`; they are not clean-install validations of this archive.

## Python use

GEMMul8 uses hook mode. Its library must be preloaded before Python starts, with global emulation disabled so the module can scope it to selected products:

```bash
export LD_PRELOAD="$MIXPREC_GEMMUL8_HOME/lib/libgemmul8.so"
export GEMMUL8_NUM_MOD_D_GEMM=0
python examples/m_gas.py
```

The essential calls are:

```python
from mixedprec import gemmul8

gemmul8.install(cderi=True, gradient=True, cderi_cache_mib=1280)
# Construct mf after install. For SMD, call mf.SMD() after install as well.
energy = gemmul8.gemmul8_kernel(mf)
grad_object = mf.nuc_grad_method()
grad_object.grid_response = True
gradient = grad_object.kernel()
```

Production settings are 14 fast moduli, a 0.25 GiB GEMMul8 workspace, memory-saving mode, 128-auxiliary K blocks, and a 1280 MiB SCF-lifetime CDERI cache on 8 and 24 GB cards. Use `cderi_cache_mib=0` on the tested 12 GB configuration. The cache is cleared after SCF. Set it to zero whenever other GPU work needs memory.

For a large system with gradients, the memory preflight stops before SCF or full-response gradient work if free memory is insufficient. It requires 5.5 GiB of additional headroom below 10 GiB total memory and 3.0 GiB on larger cards, rather than requiring a percentage of the whole card while SCF objects are alive. A real CUDA out-of-memory error is translated into the same clear `MemoryError`. Its message names `cderi_cache_mib=0`, `workspace_gib=0.25`, freeing GPU memory, and plain FP64. It never substitutes an unreported lane. Statistics include `requested_lane`, `actual_lane`, and `fallback_reason`.

If preloading or a prerequisite fails, the module prints `mixedprec: GEMMul8 unavailable (reason); using plain FP64.` and runs `mf.kernel()` in FP64. Do not set `GEMMUL8_NUM_MOD_D_GEMM=14` globally: that would emulate unrelated DGEMMs.

### DF-MP2

The optional DF-MP2 wrapper scopes ovov transformation, auxiliary decomposition, and pair-energy GEMMs. It can run an independent FP64 MP2 reference and return that reference if the requested correlation-energy tolerance is exceeded:

```python
from gpu4pyscf.mp import dfmp2
from mixedprec import gemmul8

gemmul8.install(mp2=True)
mp = dfmp2.DFMP2(mf)  # converged DF-RKS object
e_corr, t2 = gemmul8.gemmul8_mp2_kernel(mp, accuracy_tolerance=1e-6)
```

## Acceptance tests

Each acceptance case runs FP64 and GEMMul8 independently, twice from scratch, and uses the second run. Assertions cover:

- energy error at most `1e-6 Eh` for M, B1, B2, and K1b, gas and SMD;
- B2−B1 error at most `0.05 kJ/mol`;
- maximum gradient error at most `1e-5 Eh/bohr` and identical SCF cycle counts;
- actual GEMMul8 interception;
- missing-library, old-CUDA, inactive-preload, and unsupported-card FP64 fallbacks;
- non-zero installation-check status and the large-system memory preflight.

```bash
mixedprec-test
MIXPREC_TIGHT=1 mixedprec-test
```

Production uses `conv_tol=1e-8` and orbital-gradient threshold `1e-4`. Tight tests use `conv_tol=1e-10` and `conv_tol_grad=1e-5` for both lanes. Do not compare different convergence criteria.

For a targeted subset, set `MIXPREC_TEST_SYSTEMS`, `MIXPREC_TEST_SOLVENTS`, and a distinct `MIXPREC_TEST_TAG`. A subset is not a complete acceptance run. The test selects no persistent CDERI cache on cards with 10–20 GiB total memory; `MIXPREC_CDERI_CACHE_MIB` can override this explicitly.

## Workspace check and benchmark tables

```bash
mixedprec-check --workspace
mixedprec-table --output out/table_8gb
```

The workspace check times alternating K1b J/K shapes at 0.125, 0.25, 0.5, and 1 GiB. Larger is not automatically faster: alternating shapes can trigger repeated allocation at 1 GiB. The application default is 0.25 GiB from full application measurements, not from the microbenchmark alone.

The table command reports second-run SCF, gradient, step, peak memory, energy error, and gradient error. Useful limits are `--cderi-cache-mib`, `--workspace-gib`, `--k-workspace-gib`, `--systems`, and `--solvents`. Existing JSONL records can be converted with `--from-records`, and card JSON files merged with `--combine`.

## Limits and practical traps

- Use `cart=False` for the validated DF path. A Cartesian def2-TZVP DF calculation produced a 0.31 Eh error during development and is unsupported.
- Call `gemmul8.install()` before `mf.SMD()` and before benchmark timers.
- The installer creates CUDA library paths and a cuSOLVER compatibility link for this pinned environment; do not copy them into another CUDA environment.
- K1b on 8 GB peaked at 5678 MiB gas and 6078 MiB SMD in the selected measurements. On 12 GB it requires `cderi_cache_mib=0` and a 0.25 GiB workspace.
- Full K1b AO retention would need about 34.4 GiB; the optional SCF AO cache is off.
- DF-CDERI did not fit the tested 24 GB + 16 GB host-memory configuration for valinomycin, C70H142, C94H190, or the all-cc-pVTZ comparison set. See `BENCHMARKS.md`.
- Report paired production and tight errors separately. A speedup with errors beyond the acceptance limits is a failed result.

## Reproduction and citations

`BENCHMARKS.md` contains the complete card and published-comparison tables. Raw card data are in `benchmarks/raw/cards.json`; cleaned comparison records and gradient arrays are in `benchmarks/raw/terachem/`. The fixed-density grid study is in [GRID_STUDY.md](GRID_STUDY.md). `THIRD_PARTY_NOTICES.md` gives dependency licenses, and `CITATIONS.md` lists GPU4PySCF, PySCF, GEMMul8, libxc, and the published TeraChem data source.
