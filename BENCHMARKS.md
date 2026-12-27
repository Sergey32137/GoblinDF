# Benchmarks

All speedups below are ratios within one card and one environment. Times from different cards are shown side by side only as separate measurements, never as a speedup claim. The raw card rows are in `benchmarks/raw/cards.json` and `benchmarks/raw/cards.md`.

## Test molecules

All four acceptance geometries are included in `ref/geom/`.

| name | system | atoms | charge | source and licence |
|---|---|---:|---:|---|
| M | MB_2D_p1090_p2300, C4H8N3O3P | 19 | 0 | In-house QM-1/ORCA `job.engrad` geometry; distributed with GoblinDF under Apache-2.0 |
| B1 | BR_2D_p1a060_p1b030, C5H10N3O6P2 | 26 | −1 | In-house QM-1 reference geometry; distributed with GoblinDF under Apache-2.0 |
| B2 | BR_2D_p1a060_p1b060, C5H10N3O6P2 | 26 | −1 | In-house QM-1 reference geometry; distributed with GoblinDF under Apache-2.0 |
| K1b | `React_PO_IS_3OH_OS`, cluster 1b, C9H27MgN3O14P2 | 56 | 0 | Wang et al., JACS 2026, [doi:10.1021/jacs.6c06167](https://doi.org/10.1021/jacs.6c06167), supporting information; CC BY 4.0 |

## Eight-case card comparison

M, B1, and B2 use ωB97X-D3/6-31+G(d,p); K1b uses B3LYP-D4/def2-TZVP. All use spherical functions, RI-JK `def2-universal-jkfit`, grid `(99,590)`, full-response XC gradients, `conv_tol=1e-8`, and production orbital-gradient threshold `1e-4`. Reported times are second runs from scratch. `FP64` is native double precision; `GEMMul8-14` is 14-modulus fast INT8 emulation of selected FP64 GEMMs with the remaining work unchanged. Gas/SMD peak memory is process device memory from NVML.

Step gains, including the deliberately retained small-molecule results:

| card | system | gas FP64 / GEMMul8 step (s) | gas gain | SMD FP64 / GEMMul8 step (s) | SMD gain |
|---|---|---:|---:|---:|---:|
| RTX 4060 Ti, 8 GB | M | 10.978 / 8.932 | 1.229× | 16.105 / 14.538 | 1.108× |
| RTX 4060 Ti, 8 GB | B1 | 24.362 / 16.617 | 1.466× | 38.186 / 30.283 | 1.261× |
| RTX 4060 Ti, 8 GB | B2 | 23.688 / 16.107 | 1.471× | 37.356 / 30.030 | 1.244× |
| RTX 4060 Ti, 8 GB | K1b | 235.368 / 111.096 | 2.119× | 238.299 / 122.522 | 1.945× |
| RTX 3080 Ti, 12 GB | M | 6.743 / 5.118 | 1.318× | 9.701 / 8.266 | 1.174× |
| RTX 3080 Ti, 12 GB | B1 | 15.699 / 9.744 | 1.611× | 23.943 / 17.906 | 1.337× |
| RTX 3080 Ti, 12 GB | B2 | 15.243 / 9.675 | 1.575× | 23.323 / 17.844 | 1.307× |
| RTX 3080 Ti, 12 GB | K1b | 153.086 / 66.694 | 2.296× | 152.563 / 76.229 | 2.001× |
| RTX 3090, 24 GB | M | 6.661 / 4.938 | 1.349× | 9.575 / 8.011 | 1.195× |
| RTX 3090, 24 GB | B1 | 15.150 / 9.268 | 1.635× | 23.133 / 17.322 | 1.335× |
| RTX 3090, 24 GB | B2 | 14.751 / 9.190 | 1.605× | 22.778 / 17.220 | 1.323× |
| RTX 3090, 24 GB | K1b | 139.876 / 60.820 | 2.300× | 140.881 / 70.410 | 2.002× |

The 8 and 24 GB K1b GEMMul8 rows use a 1280 MiB CDERI cache and 0.25 GiB workspace; the 12 GB rows use no persistent cache and a 0.25 GiB workspace. Every row has its own FP64 reference:

| card | memory (GiB) | molecule | basis functions | mode | SCF (s) | gradient (s) | step (s) | peak MiB | `|ΔE|` (Eh) | max `|Δgradient|` (Eh/bohr) |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|
| NVIDIA GeForce RTX 4060 Ti | 8.0 | M gas | 242 | FP64 | 7.550 | 3.428 | 10.978 | 1806 | — | — |
| NVIDIA GeForce RTX 4060 Ti | 8.0 | M gas | 242 | GEMMul8-14 | 6.064 | 2.868 | 8.932 | 2538 | 1.48e-11 | 2.94e-10 |
| NVIDIA GeForce RTX 4060 Ti | 8.0 | B1 gas | 346 | FP64 | 17.193 | 7.169 | 24.362 | 3244 | — | — |
| NVIDIA GeForce RTX 4060 Ti | 8.0 | B1 gas | 346 | GEMMul8-14 | 11.458 | 5.158 | 16.617 | 3478 | 3.12e-10 | 1.43e-09 |
| NVIDIA GeForce RTX 4060 Ti | 8.0 | B2 gas | 346 | FP64 | 16.618 | 7.070 | 23.688 | 3084 | — | — |
| NVIDIA GeForce RTX 4060 Ti | 8.0 | B2 gas | 346 | GEMMul8-14 | 10.900 | 5.207 | 16.107 | 3384 | 2.10e-10 | 1.53e-09 |
| NVIDIA GeForce RTX 4060 Ti | 8.0 | K1b gas | 1074 | FP64 | 185.443 | 49.925 | 235.368 | 5422 | — | — |
| NVIDIA GeForce RTX 4060 Ti | 8.0 | K1b gas | 1074 | GEMMul8-14 | 80.533 | 30.563 | 111.096 | 5678 | 1.26e-09 | 3.28e-11 |
| NVIDIA GeForce RTX 4060 Ti | 8.0 | M SMD | 242 | FP64 | 10.977 | 5.128 | 16.105 | 2706 | — | — |
| NVIDIA GeForce RTX 4060 Ti | 8.0 | M SMD | 242 | GEMMul8-14 | 9.776 | 4.763 | 14.538 | 3504 | 1.52e-11 | 8.38e-10 |
| NVIDIA GeForce RTX 4060 Ti | 8.0 | B1 SMD | 346 | FP64 | 26.893 | 11.293 | 38.186 | 4876 | — | — |
| NVIDIA GeForce RTX 4060 Ti | 8.0 | B1 SMD | 346 | GEMMul8-14 | 20.960 | 9.323 | 30.283 | 5068 | 3.11e-10 | 1.05e-09 |
| NVIDIA GeForce RTX 4060 Ti | 8.0 | B2 SMD | 346 | FP64 | 26.265 | 11.090 | 37.356 | 4848 | — | — |
| NVIDIA GeForce RTX 4060 Ti | 8.0 | B2 SMD | 346 | GEMMul8-14 | 20.792 | 9.237 | 30.030 | 5044 | 2.11e-10 | 9.55e-10 |
| NVIDIA GeForce RTX 4060 Ti | 8.0 | K1b SMD | 1074 | FP64 | 179.737 | 58.562 | 238.299 | 5644 | — | — |
| NVIDIA GeForce RTX 4060 Ti | 8.0 | K1b SMD | 1074 | GEMMul8-14 | 85.072 | 37.451 | 122.522 | 6078 | 1.26e-09 | 3.04e-11 |
| NVIDIA GeForce RTX 3080 Ti | 12.0 | M gas | 242 | FP64 | 4.925 | 1.818 | 6.743 | 1904 | — | — |
| NVIDIA GeForce RTX 3080 Ti | 12.0 | M gas | 242 | GEMMul8-14 | 3.287 | 1.831 | 5.118 | 2744 | 1.48e-11 | 4.42e-10 |
| NVIDIA GeForce RTX 3080 Ti | 12.0 | B1 gas | 346 | FP64 | 11.255 | 4.443 | 15.699 | 4236 | — | — |
| NVIDIA GeForce RTX 3080 Ti | 12.0 | B1 gas | 346 | GEMMul8-14 | 6.173 | 3.571 | 9.744 | 4748 | 3.11e-10 | 1.35e-09 |
| NVIDIA GeForce RTX 3080 Ti | 12.0 | B2 gas | 346 | FP64 | 10.909 | 4.334 | 15.243 | 4132 | — | — |
| NVIDIA GeForce RTX 3080 Ti | 12.0 | B2 gas | 346 | GEMMul8-14 | 6.144 | 3.531 | 9.675 | 4720 | 2.11e-10 | 1.06e-09 |
| NVIDIA GeForce RTX 3080 Ti | 12.0 | K1b gas | 1074 | FP64 | 122.828 | 30.258 | 153.086 | 10024 | — | — |
| NVIDIA GeForce RTX 3080 Ti | 12.0 | K1b gas | 1074 | GEMMul8-14 | 48.818 | 17.875 | 66.694 | 11252 | 7.78e-10 | 5.54e-11 |
| NVIDIA GeForce RTX 3080 Ti | 12.0 | M SMD | 242 | FP64 | 6.859 | 2.842 | 9.701 | 2852 | — | — |
| NVIDIA GeForce RTX 3080 Ti | 12.0 | M SMD | 242 | GEMMul8-14 | 5.394 | 2.872 | 8.266 | 3778 | 1.46e-11 | 4.63e-10 |
| NVIDIA GeForce RTX 3080 Ti | 12.0 | B1 SMD | 346 | FP64 | 17.061 | 6.882 | 23.943 | 5300 | — | — |
| NVIDIA GeForce RTX 3080 Ti | 12.0 | B1 SMD | 346 | GEMMul8-14 | 11.940 | 5.966 | 17.906 | 5836 | 3.11e-10 | 9.93e-10 |
| NVIDIA GeForce RTX 3080 Ti | 12.0 | B2 SMD | 346 | FP64 | 16.623 | 6.701 | 23.323 | 5220 | — | — |
| NVIDIA GeForce RTX 3080 Ti | 12.0 | B2 SMD | 346 | GEMMul8-14 | 11.897 | 5.947 | 17.844 | 5756 | 2.11e-10 | 7.99e-10 |
| NVIDIA GeForce RTX 3080 Ti | 12.0 | K1b SMD | 1074 | FP64 | 117.175 | 35.388 | 152.563 | 10304 | — | — |
| NVIDIA GeForce RTX 3080 Ti | 12.0 | K1b SMD | 1074 | GEMMul8-14 | 53.590 | 22.639 | 76.229 | 11654 | 7.80e-10 | 4.85e-11 |
| NVIDIA GeForce RTX 3090 | 24.0 | M gas | 242 | FP64 | 4.880 | 1.781 | 6.661 | 1908 | — | — |
| NVIDIA GeForce RTX 3090 | 24.0 | M gas | 242 | GEMMul8-14 | 3.139 | 1.800 | 4.938 | 3362 | 1.46e-11 | 4.89e-10 |
| NVIDIA GeForce RTX 3090 | 24.0 | B1 gas | 346 | FP64 | 10.894 | 4.256 | 15.150 | 4240 | — | — |
| NVIDIA GeForce RTX 3090 | 24.0 | B1 gas | 346 | GEMMul8-14 | 5.781 | 3.488 | 9.268 | 4766 | 3.11e-10 | 2.15e-09 |
| NVIDIA GeForce RTX 3090 | 24.0 | B2 gas | 346 | FP64 | 10.579 | 4.172 | 14.751 | 4136 | — | — |
| NVIDIA GeForce RTX 3090 | 24.0 | B2 gas | 346 | GEMMul8-14 | 5.719 | 3.471 | 9.190 | 4752 | 2.10e-10 | 9.77e-10 |
| NVIDIA GeForce RTX 3090 | 24.0 | K1b gas | 1074 | FP64 | 110.827 | 29.048 | 139.876 | 17928 | — | — |
| NVIDIA GeForce RTX 3090 | 24.0 | K1b gas | 1074 | GEMMul8-14 | 43.556 | 17.264 | 60.820 | 16680 | 7.78e-10 | 4.53e-11 |
| NVIDIA GeForce RTX 3090 | 24.0 | M SMD | 242 | FP64 | 6.776 | 2.799 | 9.575 | 2430 | — | — |
| NVIDIA GeForce RTX 3090 | 24.0 | M SMD | 242 | GEMMul8-14 | 5.192 | 2.819 | 8.011 | 4398 | 1.52e-11 | 4.12e-10 |
| NVIDIA GeForce RTX 3090 | 24.0 | B1 SMD | 346 | FP64 | 16.505 | 6.628 | 23.133 | 5166 | — | — |
| NVIDIA GeForce RTX 3090 | 24.0 | B1 SMD | 346 | GEMMul8-14 | 11.461 | 5.861 | 17.322 | 5780 | 3.10e-10 | 7.22e-10 |
| NVIDIA GeForce RTX 3090 | 24.0 | B2 SMD | 346 | FP64 | 16.250 | 6.528 | 22.778 | 5080 | — | — |
| NVIDIA GeForce RTX 3090 | 24.0 | B2 SMD | 346 | GEMMul8-14 | 11.389 | 5.831 | 17.220 | 5784 | 2.11e-10 | 1.45e-09 |
| NVIDIA GeForce RTX 3090 | 24.0 | K1b SMD | 1074 | FP64 | 106.559 | 34.322 | 140.881 | 16926 | — | — |
| NVIDIA GeForce RTX 3090 | 24.0 | K1b SMD | 1074 | GEMMul8-14 | 47.621 | 22.789 | 70.410 | 17246 | 7.79e-10 | 7.40e-11 |

## Published TeraChem comparison

The acceptance suite uses spherical functions. The unsupported Cartesian def2-TZVP path produced a 0.31 Eh error. The separate comparison below uses Cartesian cc-pVDZ and is checked against direct FP64 on the same geometries; the “DF error against our direct FP64” table also shows |GEMMul8−DF FP64| ≤ 6e-8 Eh.

Source: Wang et al. (2024), [Zenodo 13328235](https://doi.org/10.5281/zenodo.13328235), CC BY 4.0. **Our rows are DF on an RTX 3090; the published TeraChem rows are direct J/K on an RTX 3090 Ti. This is not like for like.** GPU model, method, grid, convergence, and precision differ. The local DF rows use the native `cc-pVDZ-jkfit` auxiliary basis. Published rows use `dftgrid 1`, `convthre=1e-6`, `threall=1e-14`, SAD initial guess, and mixed precision with SP/DP threshold `1e-5`; local rows use `(99,590)` and `conv_tol=1e-8`. TeraChem was not run for this package.

The local calculations read the following Zenodo geometry files directly. The source files are licensed CC BY 4.0 and are not duplicated in this repository:

| geometry | source file | SHA-256 |
|---|---|---|
| C60 | `DFT_Benchmarks__geometries__organic__fullerene.xyz` | `b53db283e005a5c2a0f3a4c8b11ee9f3c9e466a88f133bc89e1e88a758ae66da` |
| C46H94 | `DFT_Benchmarks__geometries__organic__C046.xyz` | `6d637844ced93f21d16164fa7c5d1bb6d60e07ac9d655795a55177b5eea43b40` |
| taxol | `DFT_Benchmarks__geometries__organic__real_taxol_nod3.xyz` | `796af161980719845058063f296f07f55409682e07bbb00a1b3fa624a54495b7` |

`SCF`, `gradient`, and `step` are complete local wall times. `mean iteration` is the mean SCF iteration time; it is not a complete step and must not be compared with the step column. Published step/gradient component totals are not available uniformly for all systems, so those cells remain blank.

| system/basis | card | method / auxiliary basis | grid | conv. | precision | SCF (s) | gradient (s) | step (s) | mean iteration (s) |
|---|---|---|---|---|---|---:|---:|---:|---:|
| C60 cc-pVDZ | RTX 3090 | direct J/K / — | (99,590) | 1e-8 | FP64 | 317.361 | 131.245 | 448.607 | 35.256 |
| C60 cc-pVDZ | RTX 3090 | DF RI-JK / cc-pVDZ-jkfit | (99,590) | 1e-8 | FP64 | 153.563 | 49.774 | 203.337 | 12.755 |
| C60 cc-pVDZ | RTX 3090 | DF RI-JK / cc-pVDZ-jkfit | (99,590) | 1e-8 | GEMMul8-14 | 44.412 | 42.521 | 86.933 | 4.260 |
| C60 cc-pVTZ | RTX 3090 | direct J/K / — | (99,590) | 1e-8 | FP64 | 1878.325 | 1197.497 | 3075.822 | 192.062 |
| Taxol C47H51NO14 cc-pVDZ | RTX 3090 | direct J/K / — | (99,590) | 1e-8 | FP64 | 454.078 | 89.810 | 543.889 | 32.046 |
| Taxol C47H51NO14 cc-pVDZ | RTX 3090 | DF RI-JK / cc-pVDZ-jkfit | (99,590) | 1e-8 | FP64 | 413.098 | 87.859 | 500.957 | 24.644 |
| Taxol C47H51NO14 cc-pVDZ | RTX 3090 | DF RI-JK / cc-pVDZ-jkfit | (99,590) | 1e-8 | GEMMul8-14 | 113.538 | 61.347 | 174.885 | 7.202 |
| Taxol C47H51NO14 cc-pVTZ | RTX 3090 | direct J/K / — | (99,590) | 1e-8 | FP64 | 2256.505 | 804.602 | 3061.107 | 163.757 |
| C46H94 cc-pVDZ | RTX 3090 | direct J/K / — | (99,590) | 1e-8 | FP64 | 506.311 | 110.696 | 617.007 | 44.888 |
| C46H94 cc-pVDZ | RTX 3090 | DF RI-JK / cc-pVDZ-jkfit | (99,590) | 1e-8 | FP64 | 365.325 | 85.738 | 451.062 | 23.699 |
| C46H94 cc-pVDZ | RTX 3090 | DF RI-JK / cc-pVDZ-jkfit | (99,590) | 1e-8 | GEMMul8-14 | 129.915 | 71.509 | 201.424 | 8.842 |
| C46H94 cc-pVTZ | RTX 3090 | direct J/K / — | (99,590) | 1e-8 | FP64 | 2638.876 | 922.886 | 3561.762 | 243.483 |
| Valinomycin cc-pVDZ | RTX 3090 | direct J/K / — | (99,590) | 1e-8 | FP64 | 786.474 | 151.817 | 938.291 | 54.900 |
| Valinomycin cc-pVTZ | RTX 3090 | direct J/K / — | (99,590) | 1e-8 | FP64 | 4100.373 | 1364.720 | 5465.093 | 296.173 |
| C70H142 cc-pVDZ | RTX 3090 | direct J/K / — | (99,590) | 1e-8 | FP64 | 1177.866 | 253.191 | 1431.058 | 103.990 |
| C70H142 cc-pVTZ | RTX 3090 | direct J/K / — | (99,590) | 1e-8 | FP64 | 6728.857 | 2180.171 | 8909.028 | 562.750 |
| C94H190 cc-pVDZ | RTX 3090 | direct J/K / — | (99,590) | 1e-8 | FP64 | 2347.685 | 479.155 | 2826.840 | 188.703 |
| C94H190 cc-pVTZ | RTX 3090 | direct J/K / — | (99,590) | 1e-8 | FP64 | 13456.225 | 4322.362 | 17778.587 | 1128.779 |
| C46H94 cc-pVDZ | RTX 3090 Ti | direct J/K / — | dftgrid 1 | 1e-6 | mixed SP/DP 1e-5 | — | — | — | 8.610 |
| C46H94 cc-pVTZ | RTX 3090 Ti | direct J/K / — | dftgrid 1 | 1e-6 | mixed SP/DP 1e-5 | — | — | — | 78.830 |
| C70H142 cc-pVDZ | RTX 3090 Ti | direct J/K / — | dftgrid 1 | 1e-6 | mixed SP/DP 1e-5 | — | — | — | 16.880 |
| C70H142 cc-pVTZ | RTX 3090 Ti | direct J/K / — | dftgrid 1 | 1e-6 | mixed SP/DP 1e-5 | — | — | — | 179.200 |
| C94H190 cc-pVDZ | RTX 3090 Ti | direct J/K / — | dftgrid 1 | 1e-6 | mixed SP/DP 1e-5 | — | — | — | 28.160 |
| C94H190 cc-pVTZ | RTX 3090 Ti | direct J/K / — | dftgrid 1 | 1e-6 | mixed SP/DP 1e-5 | — | — | — | 339.900 |
| C60 cc-pVDZ | RTX 3090 Ti | direct J/K / — | dftgrid 1 | 1e-6 | mixed SP/DP 1e-5 | — | — | — | 5.340 |
| C60 cc-pVTZ | RTX 3090 Ti | direct J/K / — | dftgrid 1 | 1e-6 | mixed SP/DP 1e-5 | — | — | — | 74.460 |
| Taxol C47H51NO14 cc-pVDZ | RTX 3090 Ti | direct J/K / — | dftgrid 1 | 1e-6 | mixed SP/DP 1e-5 | — | — | — | 5.920 |
| Taxol C47H51NO14 cc-pVTZ | RTX 3090 Ti | direct J/K / — | dftgrid 1 | 1e-6 | mixed SP/DP 1e-5 | — | — | — | 62.450 |
| Valinomycin cc-pVDZ | RTX 3090 Ti | direct J/K / — | dftgrid 1 | 1e-6 | mixed SP/DP 1e-5 | — | — | — | 9.200 |
| Valinomycin cc-pVTZ | RTX 3090 Ti | direct J/K / — | dftgrid 1 | 1e-6 | mixed SP/DP 1e-5 | — | — | — | 112.750 |

### DF error against our direct FP64

These errors compare approximations, not just GEMMul8 with FP64. `DF−direct` includes density fitting and the auxiliary-basis effect. The signed energy error is in Eh; the gradient error is the maximum absolute component in Eh/bohr. The last two columns isolate GEMMul8 from its paired DF FP64 lane.

| system | lane | DF−direct energy | DF−direct max gradient | step (s) | GEMMul8−DF FP64 energy | GEMMul8−DF FP64 max gradient |
|---|---|---:|---:|---:|---:|---:|
| C60 | DF FP64 | +4.282714090e-4 | 1.370769853e-5 | 203.337 | — | — |
| C60 | DF GEMMul8-14 | +4.282950031e-4 | 1.370766738e-5 | 86.933 | +2.359411155e-8 | 2.322853021e-10 |
| Taxol C47H51NO14 | DF FP64 | +2.539720535e-4 | 3.997206392e-5 | 500.957 | — | — |
| Taxol C47H51NO14 | DF GEMMul8-14 | +2.540294699e-4 | 3.997209130e-5 | 174.885 | +5.741640052e-8 | 4.586091507e-10 |
| C46H94 | DF FP64 | −2.689190424e-4 | 2.460289293e-5 | 451.062 | — | — |
| C46H94 | DF GEMMul8-14 | −2.689181892e-4 | 2.460291471e-5 | 201.424 | +8.531060303e-10 | 7.942890790e-11 |

The corresponding same-DF step gains are 2.339× (C60), 2.864× (taxol), and 2.239× (C46H94), each on RTX 3090 against its own DF FP64 lane.

### Memory-limited cases

DF-CDERI construction did not fit the tested RTX 3090 24 GB configuration with 16 GB host memory for **valinomycin/cc-pVDZ, C70H142/cc-pVDZ, C94H190/cc-pVDZ, and every cc-pVTZ case**. No FP64-DF or GEMMul8 timing is invented for those failed lanes. Their direct FP64 measurements are retained above. C60, taxol, and C46H94 are the three completed cc-pVDZ/native-auxiliary DF pairs.

Cleaned inputs for these tables are `benchmarks/raw/terachem/comparison.json` and the accompanying gradient `.npy` files. They contain no executable TeraChem code.

## XC grid study

The fixed-density XC grid study is documented separately in [docs/GRID_STUDY.md](docs/GRID_STUDY.md), with links to its raw records and time fits.
