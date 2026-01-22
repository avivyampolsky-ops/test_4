#!/bin/bash
set -e

echo "Starting ATR-VMD setup for NVIDIA Jetson..."

# 1. Install System Dependencies
echo "[1/4] Installing system dependencies..."
sudo apt-get update
sudo apt-get install -y \
    build-essential \
    cmake \
    python3-dev \
    python3-pip \
    libopencv-dev \
    python3-opencv

# 2. Install Python Dependencies
# Note: We do NOT install opencv-python via pip because we want to use the
# system OpenCV (installed via apt) which has CUDA/VPI support enabled on JetPack.
echo "[2/4] Installing Python libraries..."
# On JetPack 6 (Ubuntu 22.04), we need --break-system-packages or use a venv.
# Since this is a dedicated Jetson setup script, we force install.
pip3 install --upgrade pip --break-system-packages
pip3 install numpy tqdm pybind11 setuptools --break-system-packages

# 3. Verify VPI Installation
echo "[3/4] Checking for NVIDIA VPI..."
if dpkg -l | grep -q "libnvvpi"; then
    echo "  -> NVIDIA VPI libraries found."
else
    echo "  -> WARNING: NVIDIA VPI libraries NOT found via dpkg."
    echo "     Please ensure you have installed JetPack correctly."
    echo "     Attempting to proceed anyway (build script has fallback detection)..."
fi

# 4. Build C++ Extensions
echo "[4/4] Building C++ extensions with VPI support..."
cd "$(dirname "$0")"
python3 modules/setup_translation_gpu_cpp.py build_ext --inplace

echo "--------------------------------------------------------"
echo "Setup Complete!"
echo "Run the application with: python3 main.py"
echo "--------------------------------------------------------"
