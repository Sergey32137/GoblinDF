# Windows and WSL

GoblinDF V1 supports Linux only. Native Windows cannot run the bash installer or use the required `LD_PRELOAD` mechanism.

Two WSL2 trials were run on one machine (Windows 11, RTX 4060, Ubuntu 24.04 under WSL2).

- 26 December 2026, driver 610.88 (CUDA 13.3 inside WSL2): installation completed, but stock GPU4PySCF 1.9.4 crashed in libxc before GoblinDF was involved.
- 28 December 2026, driver 621.47 (CUDA 13.5 inside WSL2, matching the CUDA runtime of the environment): stock GPU4PySCF 1.9.4 without GoblinDF crashed at the same place, on the first exchange-correlation evaluation (water, B3LYP/def2-SVP, density fitting).

So the driver and CUDA version mismatch is ruled out as the cause. The crash is in the GPU4PySCF libxc layer under WSL2, not in GoblinDF. The cause is unknown. WSL2 is not supported in this release.
