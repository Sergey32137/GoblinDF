#!/bin/bash
set -eo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
ENV_NAME=${MIXPREC_ENV_NAME:-mixedprec}
GEMMUL8_HOME=${MIXPREC_GEMMUL8_HOME:-$HOME/opt/gemmul8}
GEMMUL8_COMMIT=a94ac1c3d3b0d0e03d9613be2689a93a4c8c9239

if [[ "${MIXPREC_SKIP_ENV_CREATE:-0}" != 1 ]]; then
    eval "$(~/.local/bin/micromamba shell hook -s bash)"
    if micromamba env list | awk '{print $1}' | grep -Fxq "$ENV_NAME"; then
        echo "Environment '$ENV_NAME' already exists; choose MIXPREC_ENV_NAME or remove it first." >&2
        exit 1
    fi
    micromamba create -y -n "$ENV_NAME" -c conda-forge \
        python=3.11 pip cuda-nvcc=13.2 gcc_linux-64=14 gxx_linux-64=14 make
fi
eval "$(~/.local/bin/micromamba shell hook -s bash)"
micromamba activate "$ENV_NAME"
SITE="$CONDA_PREFIX/lib/python3.11/site-packages"
python -m pip install -e "$ROOT"
python -c 'import pynvml; from mixedprec.check import check_platform; pynvml.nvmlInit(); check_platform(pynvml)'
python -c 'import cupy as cp; print("CuPy", cp.__version__, "CUDA runtime", cp.cuda.runtime.runtimeGetVersion())'
nvcc --version
LINK_DIR="$CONDA_PREFIX/lib/mixedprec-cuda"
mkdir -p "$LINK_DIR"
ln -sf "$SITE/nvidia/cu13/lib/libcublas.so.13" "$LINK_DIR/libcublas.so"
ln -sf "$SITE/nvidia/cu13/lib/libcublasLt.so.13" "$LINK_DIR/libcublasLt.so"
if [[ -z "${NVML_LIB:-}" ]]; then
    if command -v ldconfig >/dev/null 2>&1; then
        LDCONFIG=$(command -v ldconfig)
    elif [[ -x /sbin/ldconfig ]]; then
        LDCONFIG=/sbin/ldconfig
    elif [[ -x /usr/sbin/ldconfig ]]; then
        LDCONFIG=/usr/sbin/ldconfig
    else
        echo "Cannot find ldconfig; set NVML_LIB to the full libnvidia-ml.so.1 path." >&2
        exit 1
    fi
    NVML_LIB=$("$LDCONFIG" -p | awk '/libnvidia-ml.so.1 /{path=$NF} END{print path}')
fi
if [[ -z "$NVML_LIB" || ! -f "$NVML_LIB" ]]; then
    echo "Cannot find libnvidia-ml.so.1; set NVML_LIB to its full path." >&2
    exit 1
fi
ln -sf "$NVML_LIB" "$LINK_DIR/libnvidia-ml.so"
export CPATH="$SITE/nvidia/cu13/include:${CPATH:-}"
export LIBRARY_PATH="$LINK_DIR:$SITE/nvidia/cu13/lib:$CONDA_PREFIX/lib:${LIBRARY_PATH:-}"

if [[ "${MIXPREC_SKIP_GEMMUL8_BUILD:-0}" != 1 ]]; then
    if [[ ! -d "$GEMMUL8_HOME/.git" ]]; then
        mkdir -p "$(dirname "$GEMMUL8_HOME")"
        git clone https://github.com/RIKEN-RCCS/GEMMul8.git "$GEMMUL8_HOME"
    fi
    git -C "$GEMMUL8_HOME" checkout --quiet "$GEMMUL8_COMMIT"
    actual=$(git -C "$GEMMUL8_HOME" rev-parse HEAD)
    if [[ "$actual" != "$GEMMUL8_COMMIT" ]]; then
        echo "GEMMul8 at $GEMMUL8_HOME is $actual, expected $GEMMUL8_COMMIT" >&2
        exit 1
    fi
    if [[ -z "${GPU_ARCH:-}" ]]; then
        if command -v nvidia-smi >/dev/null 2>&1; then
            NVIDIA_SMI=$(command -v nvidia-smi)
        else
            echo "Cannot find nvidia-smi; set GPU_ARCH explicitly." >&2
            exit 1
        fi
        capability=$("$NVIDIA_SMI" --query-gpu=compute_cap --format=csv,noheader | head -n 1)
        GPU_ARCH=${capability//./}
    fi
    make -C "$GEMMUL8_HOME" -j"${MIXPREC_BUILD_JOBS:-4}" \
        BACKEND=cuda CUDA_PATH="$CONDA_PREFIX" GPU_ARCH="$GPU_ARCH" \
        OPS="gemm" OZ2_BACKENDS="INT8"
fi

mkdir -p "$SITE/nvidia/cusolver/lib" "$CONDA_PREFIX/etc/conda/activate.d"
ln -sf ../../cu13/lib/libcusolver.so.12 "$SITE/nvidia/cusolver/lib/libcusolver.so"
cat > "$CONDA_PREFIX/etc/conda/activate.d/mixedprec.sh" <<EOF
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_PATH=\$CONDA_PREFIX
export LD_LIBRARY_PATH=\$CONDA_PREFIX/lib/python3.11/site-packages/nvidia/cu13/lib:\$CONDA_PREFIX/lib:\${LD_LIBRARY_PATH:-}
export CPATH=\$CONDA_PREFIX/lib/python3.11/site-packages/nvidia/cu13/include:\${CPATH:-}
export LIBRARY_PATH=\$CONDA_PREFIX/lib/mixedprec-cuda:\$CONDA_PREFIX/lib/python3.11/site-packages/nvidia/cu13/lib:\$CONDA_PREFIX/lib:\${LIBRARY_PATH:-}
export MIXPREC_GEMMUL8_HOME=${GEMMUL8_HOME}
export MIXPREC_ROOT=${ROOT}
EOF

write_launcher() {
    local name=$1
    local module=$2
    cat > "$CONDA_PREFIX/bin/$name" <<EOF
#!/bin/bash
set -eo pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=\${OMP_NUM_THREADS:-4}
export MIXPREC_GEMMUL8_HOME=\${MIXPREC_GEMMUL8_HOME:-$GEMMUL8_HOME}
export MIXPREC_ROOT=\${MIXPREC_ROOT:-$ROOT}
export LD_PRELOAD=\$MIXPREC_GEMMUL8_HOME/lib/libgemmul8.so
export GEMMUL8_NUM_MOD_D_GEMM=0
exec "$CONDA_PREFIX/bin/python" -m $module "\$@"
EOF
    chmod +x "$CONDA_PREFIX/bin/$name"
}
write_launcher mixedprec-check mixedprec.check
write_launcher goblindf-check mixedprec.check
write_launcher mixedprec-table mixedprec.table
write_launcher goblindf-table mixedprec.table
for test_name in mixedprec-test goblindf-test; do
cat > "$CONDA_PREFIX/bin/$test_name" <<EOF
#!/bin/bash
set -eo pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=\${OMP_NUM_THREADS:-4}
export MIXPREC_GEMMUL8_HOME=\${MIXPREC_GEMMUL8_HOME:-$GEMMUL8_HOME}
export MIXPREC_ROOT=\${MIXPREC_ROOT:-$ROOT}
export LD_PRELOAD=\$MIXPREC_GEMMUL8_HOME/lib/libgemmul8.so
export GEMMUL8_NUM_MOD_D_GEMM=0
exec "$CONDA_PREFIX/bin/python" -m unittest discover -s "$ROOT/tests" -v
EOF
    chmod +x "$CONDA_PREFIX/bin/$test_name"
done

printf '\nInstalled. Next commands:\n'
printf '  eval "$(~/.local/bin/micromamba shell hook -s bash)"; micromamba activate %s\n' "$ENV_NAME"
printf '  goblindf-check\n'
