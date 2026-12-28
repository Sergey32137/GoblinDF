# GoblinDF

[![DOI](https://zenodo.org/badge/github/1513179451.svg)](https://doi.org/10.5281/zenodo.25701737)

**A free, open-source alternative to TeraChem for small and medium-sized molecules, on the gaming card you already own.**

GoblinDF is an add-on for [GPU4PySCF](https://github.com/pyscf/gpu4pyscf). It makes density-fitted DFT energies and gradients up to 2.3 times faster on consumer NVIDIA cards and gives the same answer as ordinary double precision to within about 10⁻⁹ Eh in our tests. It does not modify GPU4PySCF or PySCF.

Made at Drunk Goblin Labs, a home laboratory. We needed it for our own chemistry and could not justify a data-center GPU.

The code was written by AI coding agents under human direction. Every number in this repository was measured on our own cards, and each release was checked by an independent reviewer that did not write the code. If you find an error, please tell us.

The Python package and environment are named `mixedprec`.

## Why it works

Consumer NVIDIA cards are fast in low precision and deliberately slow in double precision. Quantum chemistry needs double precision. Much of a density-fitted calculation is matrix multiplication, and [GEMMul8](https://github.com/RIKEN-RCCS/GEMMul8) can build a double-precision matrix product out of many fast INT8 products. GoblinDF sends the large matrix products of a DFT step through GEMMul8 and leaves everything else in native double precision.

## What you gain

One full step (SCF + gradient) for a 56-atom cluster, B3LYP-D4/def2-TZVP, 1074 basis functions, (99,590) grid. Each row compares a card with itself.

| card | FP64 | GoblinDF | gain, gas phase | gain, SMD solvent |
|---|---:|---:|---:|---:|
| RTX 4060 Ti, 8 GB | 235.4 s | 111.1 s | **2.1×** | 1.9× |
| RTX 3080 Ti, 12 GB | 153.1 s | 66.7 s | **2.3×** | 2.0× |
| RTX 3090, 24 GB | 139.9 s | 60.8 s | **2.3×** | 2.0× |

(Times are for the gas phase.)

**Small molecules gain less:**

| system | basis functions | level | gain, gas phase | gain, SMD solvent |
|---|---:|---|---:|---:|
| 19 atoms | 242 | ωB97X-D3/6-31+G(d,p) | 1.2–1.3× | 1.1–1.2× |
| 26 atoms, two geometries | 346 | ωB97X-D3/6-31+G(d,p) | 1.5–1.6× | 1.2–1.3× |
| 56 atoms | 1074 | B3LYP-D4/def2-TZVP | 2.1–2.3× | 1.9–2.0× |

Across eight test cases on three cards, the largest difference from double precision was 1.3 × 10⁻⁹ Eh in energy and 2.2 × 10⁻⁹ Eh/bohr in any gradient component. Full tables and raw data are in [BENCHMARKS.md](BENCHMARKS.md).

## Compared with TeraChem

TeraChem is a commercial program known for fast DFT on consumer GPUs. We compared our SCF iteration times with its published results (Wang et al., 2024) for the same geometries, functional and basis set, B3LYP/cc-pVDZ:

| molecule | basis functions | GoblinDF, RTX 3090 | TeraChem, RTX 3090 Ti (published) |
|---|---:|---:|---:|
| fullerene C60 | 900 | 4.3 s | 5.3 s |
| C46H94 | 1160 | 8.8 s | 8.6 s |
| taxol | 1185 | 7.2 s | 5.9 s |

**This is not a like-for-like race.** GoblinDF uses density fitting and TeraChem computes the integrals directly; the cards, integration grids and convergence thresholds also differ. Density fitting adds a small error of its own, 0.25 to 0.43 mEh in total energy for these three molecules. The table shows that the speeds are of the same order at this size, and no more than that.

This separate comparison uses Cartesian cc-pVDZ. Its DF and GEMMul8 results were checked against direct FP64 on the same geometries: the table “DF error against our direct FP64” in [BENCHMARKS.md](BENCHMARKS.md) gives |GEMMul8−DF FP64| ≤ 6e-8 Eh. It says nothing about Cartesian def2-TZVP, which remains unsupported.

For larger molecules TeraChem is ahead: density fitting runs out of memory, and this release has no answer to that yet.

GoblinDF is an independent project and is not affiliated with PetaChem, the maker of TeraChem.

## Coming next: large molecules

We are working on a second part, a fast direct path that does not store density-fitting tensors and is meant for molecules too large for this release. It is not ready and we give no date. Watch this repository for announcements.

## NVIDIA cuEST

NVIDIA has its own library for this kind of calculation, [cuEST](https://developer.nvidia.com/cuest). GPU4PySCF 1.9.4 already contains an interface to it (`gpu4pyscf/lib/cuest_wrapper.py`), so the environment you set up for GoblinDF is a good starting point if you want to try it. It is a separate path, not used by GoblinDF, and we have not tested the two together.

cuEST is not open source. We do not ship it; you install it yourself and accept NVIDIA's license. We have run it on our own cards. The license agreement does not allow us to publish the timings without NVIDIA's written permission, so we cannot share them here. We suggest you try it on your own card and your own molecules.

## Is it for you?

**Yes, if** you run closed-shell DFT with density fitting on one consumer NVIDIA card, with LDA, GGA or hybrid functionals, in the gas phase or with SMD, and your molecules have several hundred basis functions or more.

**Not yet, if** you need:

- open-shell systems, meta-GGA functionals or nonlocal correlation;
- Cartesian def2-TZVP: that path produced a 0.31 Eh error and is not supported. Use spherical functions, `cart=False`. The separate cc-pVDZ comparison is described above;
- several GPUs;
- Windows: this release is for Linux only. Native Windows cannot work (bash installer, `LD_PRELOAD`). Two WSL2 trials on the same machine (Windows 11, RTX 4060; driver 610.88 with CUDA 13.3, then driver 621.47 with CUDA 13.5) gave the same result: stock GPU4PySCF 1.9.4 crashed in libxc before GoblinDF was involved. Updating the driver did not help; the cause is unknown, so WSL2 is not supported either; see [docs/WINDOWS.md](docs/WINDOWS.md);
- large molecules. The largest we have run with this release has 1185 basis functions, on a 24 GB card; at 1620 functions density fitting ran out of memory.

## Install

You need Linux, `git`, [micromamba](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html), an NVIDIA driver and one NVIDIA GPU with compute capability 7.5 or newer (RTX 20 series or later). Tested with Linux driver **595.112.07**; older drivers were not tested. The installer and `goblindf-check` refuse to run under WSL.

```bash
git clone https://github.com/Sergey32137/GoblinDF.git
cd GoblinDF
bash scripts/install.sh
eval "$(micromamba shell hook -s bash)"
micromamba activate mixedprec
goblindf-check
```

The installer creates its own environment and builds GEMMul8 for your card. The check runs one small molecule both ways and takes about a minute. It should end with:

```text
works, answer agrees with FP64
```

## Use

GEMMul8 must be loaded before Python starts:

```bash
export LD_PRELOAD="$MIXPREC_GEMMUL8_HOME/lib/libgemmul8.so"
export GEMMUL8_NUM_MOD_D_GEMM=0
```

Then:

```python
from mixedprec import gemmul8

gemmul8.install(cderi=True, gradient=True, cderi_cache_mib=1280)

# Build your density-fitted RKS object `mf` here, as usual.
# For solvent, call mf.SMD() after gemmul8.install().

energy = gemmul8.gemmul8_kernel(mf)

grad = mf.nuc_grad_method()
grad.grid_response = True
gradient = grad.kernel()
```

On a 12 GB card, large molecules need `cderi_cache_mib=0`. Settings for each memory size, DF-MP2 and all options are in [docs/USAGE.md](docs/USAGE.md). The `goblindf-check`, `goblindf-test`, and `goblindf-table` commands are also available as `mixedprec-check`, `mixedprec-test`, and `mixedprec-table`.

## If something is missing

If GEMMul8 is absent, CUDA is too old or the card is not supported, the calculation runs in ordinary double precision and says so in one line. The statistics record the requested path and the path actually used, so a slow run cannot pass for a fast one.

## Please check us

```bash
goblindf-test
```

This runs the eight test cases in both precisions on your card and compares energies, gradients and SCF cycle counts. We have tested three cards, four structures and the two levels of theory above, and we claim nothing beyond that. If your numbers disagree with ours, please open an issue with your card, driver version and the output of `goblindf-check`. Negative results are welcome.

## How it was tested

Every result in the acceptance suite is compared with plain double precision on the same card. Two further force tests (finite differences, and the sum of forces and torque) were written independently, without reading the module's code.

## Built on

This project adds a thin layer to other people's work. If you publish results obtained with it, please cite GPU4PySCF, PySCF, GEMMul8 and libxc; references are in [CITATIONS.md](CITATIONS.md).

## License

Apache-2.0. Dependencies keep their own licenses, listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
