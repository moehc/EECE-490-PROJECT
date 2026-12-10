#!/usr/bin/env bash
# One-time setup of OPCA with CUDA in WSL2 (Ubuntu 24.04) on the demo laptop. Run inside WSL from the OPCA
# source folder:   bash laptop/setup_wsl.sh
# 1. checks that the Windows NVIDIA driver is visible in WSL (nvidia-smi);
# 2. installs the build tools and NVIDIA's CUDA 12.8 toolkit for WSL (no driver: WSL uses the Windows one);
# 3. builds opca-inferd, opca-gatewayd, opca-bench, opca-keys and opca-ca with the cuda preset (20-40 min).
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv \
    || { echo "nvidia-smi not found in WSL: update the Windows NVIDIA driver and WSL (wsl --update)" >&2; exit 1; }
sudo apt-get update
sudo apt-get install -y build-essential cmake ninja-build git curl libssl-dev libsqlite3-dev python3 wget
if ! command -v nvcc >/dev/null && [[ ! -x /usr/local/cuda/bin/nvcc ]]; then
    # NVIDIA's repository for WSL-Ubuntu: toolkit only, never a Linux driver (that would break WSL's GPU access).
    tmp=$(mktemp -d)
    wget -q -O "$tmp/cuda-keyring.deb" https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-keyring_1.1-1_all.deb
    sudo dpkg -i "$tmp/cuda-keyring.deb"
    sudo apt-get update
    sudo apt-get install -y cuda-toolkit-12-8
fi
export PATH=/usr/local/cuda/bin:$PATH
nvcc --version | tail -n 1
cd "$root"
cmake --preset cuda -DOPCA_BUILD_TESTS=OFF -DOPCA_WARNINGS_AS_ERRORS=OFF -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build --preset cuda --parallel "$(nproc)" --target opca-inferd opca-gatewayd opca-bench opca-keys opca-ca
echo "built: $root/build/cuda"
