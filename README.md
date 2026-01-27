# ATR-VMD: Automatic Target Recognition & Video Motion Detection

This project implements a robust pipeline for detecting and tracking moving targets from a moving camera platform. It utilizes frame registration (homography or translation), background subtraction, and Kalman filtering to identify and track objects of interest.

## Features

*   **Moving Camera Support:** Stabilizes video feeds using feature-based registration (Homography or Direct Translation).
*   **Optimized for Jetson:** Includes hardware-accelerated SIFT implementation using **CudaSift**.
*   **Robust Tracking:** Uses Kalman Filtering with IoU matching to track objects through occlusions and motion.
*   **Modular Design:** Separate modules for registration, detection, and tracking.

## Requirements

*   **Hardware:** NVIDIA Jetson Orin NX (recommended for GPU support) or standard x86_64 PC with NVIDIA GPU.
*   **OS:** Ubuntu 20.04 / 22.04 (JetPack 5.x or 6.x recommended).
*   **Dependencies:**
    *   Python 3.8+
    *   OpenCV with CUDA support (provided by JetPack via `python3-opencv`)
    *   `numpy`, `tqdm`, `pybind11`
    *   `cuda-toolkit` (for CudaSift)

## Installation & Setup

1.  **Clone the repository:**
    ```bash
    git clone <repo_url>
    cd ATR-VMD
    ```

2.  **Option A: Run with Docker (Recommended Development Flow)**

    This method isolates dependencies and uses the official NVIDIA L4T container. It starts a development shell where you can run code interactively or attach VS Code.

    ```bash
    # 1. Allow the script to run
    chmod +x docker_run.sh

    # 2. Build and Start Container
    ./docker_run.sh
    ```

    **This will:**
    *   Build the image with all dependencies and CudaSift support.
    *   Mount your current source code directory to `/app`.
    *   Mount `./data` and `./results` for file access.
    *   Drop you into a `bash` shell inside the container.

    **Running the code:**
    Once inside the container shell:
    ```bash
    python3 main.py --data-path data/your_video.mp4 --out-dir results
    ```

    **Using VS Code (Live Development):**
    *   The script mounts your local code to `/app` inside the container.
    *   **Edit on Host:** You can edit files (`main.py`, etc.) in VS Code on your Jetson, and changes appear instantly inside the container.
    *   **Run in Container:** Use the container shell to run the updated code.

    *Alternatively, attach fully:*
    *   Install the "Dev Containers" extension in VS Code.
    *   Run `./docker_run.sh` to start the container.
    *   In VS Code, select "Attach to Running Container" and choose `atr-vmd-jetson`.

3.  **Option B: Native Setup on Jetson**

    If you prefer running directly on the OS:

    ```bash
    chmod +x setup_jetson.sh
    ./setup_jetson.sh
    ```

    *This script performs the following:*
    *   Installs `libopencv-dev` and `python3-opencv` via `apt` (ensuring hardware acceleration support).
    *   Installs Python dependencies (`numpy`, `tqdm`, `pybind11`).
    *   Clones and builds `CudaSift` locally.
    *   Builds the `translation_gpu_cpp` extension with CudaSift linked.

    > **Note:** Do **not** install `opencv-python` or `opencv-contrib-python` via pip on the Jetson, as these wheels usually lack CUDA support.

## Usage

### Running with CudaSift

By default, the system is configured to use SIFT for homography registration. If you have run the setup script or use Docker on a Jetson, it will automatically use the hardware-accelerated CudaSift path.

```bash
# Example command inside Docker or Native:
python3 main.py --data-path /app/data/my_video.mp4 --out-dir /app/results
```

**Key Arguments:**
*   `--data-path`: Path to a video file or a directory of images.
*   `--out-dir`: Directory where results (videos, masks, debug logs) will be saved.
*   `--start-frame` / `--end-frame`: Process a specific video segment.

### Configuration

You can tweak the algorithms in `main.py` by modifying the global variables at the top of the file:

*   **`feature_extractor`**: Set to `FeatureExtractorType.SIFT` for best accuracy/performance on Jetson (requires CudaSift build).
*   **`registration_mode`**: `"homography"` (slower, more robust) or `"translation"` (faster, simpler).
*   **`use_cuda`**: Set to `True` to enable GPU paths.

## Troubleshooting

**"No CUDA devices found" error:**
*   Ensure you are running on a Jetson device with JetPack installed.
*   Verify GPU access: `nvidia-smi` (or `jtop` on Jetson).
*   Rebuild the extensions: `./setup_jetson.sh` (or rebuild Docker).

**Performance is slow:**
*   Ensure `use_cuda = True` in `main.py`.
*   Check that the C++ extensions were built successfully. If the build fails, the system falls back to Python implementations which are significantly slower.
