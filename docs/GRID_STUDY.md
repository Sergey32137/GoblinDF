# XC grid density on a fixed FP64 density

These measurements are not production recommendations and do not change the default `(99,590)` grid. Each row uses `nwchem_prune` and the same converged FP64 density for the molecule; no SCF is run per grid. Errors are relative to `(99,590)` **on that fixed density**. Fock cold/warm are the first and second `nr_rks` calls after grid construction; XC gradient is one direct FP64 `get_exc` call. The grid remains the user's choice, and neither `(20,50)` nor `(35,110)` is recommended for production.

C70H142/cc-pVDZ:

| grid | points | points/atom | Fock cold (s) | Fock warm (s) | XC grad (s) | XC energy error (Eh) | electron error | max grad error (Eh/bohr) | RMS grad error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20,50 | 259,584 | 1,224.45 | 2.873 | 2.530 | 8.169 | 0.00785802 | 0.0310970 | 0.00140584 | 0.000325122 |
| 35,110 | 611,072 | 2,882.42 | 5.363 | 4.891 | 14.417 | 0.00183335 | 0.0112598 | 0.000378766 | 0.0000806692 |
| 50,194 | 1,403,648 | 6,620.98 | 10.887 | 9.853 | 28.136 | 0.000169309 | 0.000443588 | 0.0000994633 | 0.0000206273 |
| 75,302 | 3,095,296 | 14,600.45 | 22.388 | 20.093 | 56.512 | 0.000196150 | 0.00190301 | 0.0000272658 | 0.0000059683 |
| 99,590 | 6,910,464 | 32,596.53 | 47.272 | 42.126 | 117.046 | 0 | 0 | 0 | 0 |

K1b/def2-TZVP:

| grid | points | points/atom | Fock cold (s) | Fock warm (s) | XC grad (s) | XC energy error (Eh) | electron error | max grad error (Eh/bohr) | RMS grad error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20,50 | 68,864 | 1,229.71 | 0.393 | 0.336 | 1.219 | 0.0191308 | 0.0159869 | 0.00353366 | 0.000671480 |
| 35,110 | 160,768 | 2,870.86 | 0.763 | 0.651 | 2.341 | 0.0000976894 | 0.000467328 | 0.000957398 | 0.000141933 |
| 50,194 | 367,104 | 6,555.43 | 1.488 | 1.316 | 4.640 | 0.0000124122 | 0.0000720058 | 0.000225620 | 0.0000437039 |
| 75,302 | 807,680 | 14,422.86 | 3.027 | 2.661 | 9.228 | 0.0000334149 | 0.000113609 | 0.0000877604 | 0.0000185783 |
| 99,590 | 1,795,840 | 32,068.57 | 6.270 | 5.527 | 18.998 | 0 | 0 | 0 | 0 |

TeraChem's C70 output reports 2539 points/atom. Parent-grid matching selects `(20,50)`, but after our pruning it provides only 1224.45 points/atom; `(35,110)` is closest by actual points with 2882.42. Consequently, the separate 497.531 s `(20,50)` run is not presented as a TeraChem-like comparison.

Raw records and linear time fits are in `benchmarks/raw/grid/grid_scan.json` and `grid_analysis.json`. The fitted Fock/XC-gradient slopes are 5.9333e-6/1.6337e-5 s per point for C70H142 and 2.9941e-6/1.0239e-5 for K1b.
