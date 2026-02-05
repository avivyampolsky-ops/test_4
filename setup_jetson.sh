#!/bin/bash
set -e

echo "Starting ATR-VMD setup for NVIDIA Jetson (with CudaSift)..."

# 1. Install System Dependencies
echo "[1/5] Installing system dependencies..."
# On JetPack 6 (Ubuntu 22.04), we need --break-system-packages or use a venv.
# Since this is a dedicated Jetson setup script, we force install.
sudo apt-get update
sudo apt-get install -y \
    build-essential \
    cmake \
    python3-dev \
    python3-pip \
    libopencv-dev \
    python3-opencv \
    git

# 2. Install Python Dependencies
echo "[2/5] Installing Python libraries..."
pip3 install --upgrade pip --break-system-packages
pip3 install numpy tqdm pybind11 setuptools --break-system-packages

# 3. Build CudaSift
echo "[3/5] Building CudaSift..."
if [ ! -d "extern/CudaSift" ]; then
    mkdir -p extern
    cd extern
    git clone https://github.com/Celebrandil/CudaSift.git
    cd CudaSift
    # Ensure CMakeLists exists (it does in the repo)
    # Build with -fPIC so the static lib can be linked into our Python extension shared object
    cmake . -DCMAKE_CUDA_ARCHITECTURES="native" -DCMAKE_POSITION_INDEPENDENT_CODE=ON
    make -j$(nproc)
    cd ../..
else
    echo "  -> extern/CudaSift already exists. Skipping clone."
    # We still check if lib exists, if not rebuild
    if [ ! -f "extern/CudaSift/libcudaSift.a" ]; then
        cd extern/CudaSift
        cmake . -DCMAKE_CUDA_ARCHITECTURES="native" -DCMAKE_POSITION_INDEPENDENT_CODE=ON
        make -j$(nproc)
        cd ../..
    fi
fi

# 4. Build C++ Extensions
echo "[4/5] Building C++ extensions with CudaSift support..."
python3 modules/setup_translation_gpu_cpp.py build_ext --inplace

echo "--------------------------------------------------------"
echo "Setup Complete!"
echo "Run the application with: python3 main.py"
echo "--------------------------------------------------------"
