# Windows and WSL

GoblinDF V1 supports Linux only. Native Windows cannot run the bash installer or use the required `LD_PRELOAD` mechanism.

One WSL2 trial used Windows 11, an RTX 4060, and driver 610.88. Installation completed, but stock GPU4PySCF 1.9.4 crashed in libxc before GoblinDF was involved. The cause is unknown. WSL2 is not supported in this release.
