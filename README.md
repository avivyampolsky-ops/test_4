# ATR-VMD: Automatic Target Recognition & Video Motion Detection

This project implements a robust pipeline for detecting and tracking moving targets from a moving camera platform. It utilizes frame registration (homography or translation), background subtraction, and Kalman filtering to identify and track objects of interest.

## Features

*   **Moving Camera Support:** Stabilizes video feeds using feature-based registration (Homography or Direct Translation).
*   **Optimized for Jetson:** Includes hardware-accelerated SIFT implementation using **NVIDIA VPI** (Vision Programming Interface).
*   **Robust Tracking:** Uses Kalman Filtering with IoU matching to track objects through occlusions and motion.
*   **Modular Design:** Separate modules for registration, detection, and tracking.

## Requirements

*   **Hardware:** NVIDIA Jetson Orin NX (recommended for VPI support) or standard x86_64 PC with NVIDIA GPU.
*   **OS:** Ubuntu 20.04 / 22.04 (JetPack 5.x or 6.x recommended).
*   **Dependencies:**
    *   Python 3.8+
    *   `numpy`
    *   `opencv-contrib-python` (standard OpenCV 4.5+ with CUDA support is required for GPU features)
    *   `tqdm`
    *   `pybind11` (for building C++ extensions)

## Installation & Setup

1.  **Clone the repository:**
    ```bash
    git clone <repo_url>
    cd ATR-VMD
    ```

2.  **Install Python dependencies:**
    ```bash
    pip install numpy opencv-contrib-python tqdm pybind11
    ```

3.  **Build C++ Extensions (Critical for VPI SIFT):**

    To enable the optimized VPI SIFT backend, you must compile the C++ modules on your Jetson device. The build script automatically detects NVIDIA VPI libraries.

    ```bash
    python modules/setup_translation_gpu_cpp.py build_ext --inplace
    ```

    *   **On Jetson:** If VPI is found, the build log will show `Found NVIDIA VPI...` and compile with `-DENABLE_VPI`.
    *   **On PC (No VPI):** The script will gracefully fall back to standard OpenCV implementations (CPU-based SIFT).

## Usage

### Running with VPI SIFT (Recommended for Jetson)

By default, the system is configured to use SIFT for homography registration. If you have built the extensions on a Jetson with VPI, it will automatically use the hardware-accelerated path.

```bash
python main.py --data-path /path/to/your/video.mp4 --out-dir ./results
```

**Key Arguments:**
*   `--data-path`: Path to a video file or a directory of images.
*   `--out-dir`: Directory where results (videos, masks, debug logs) will be saved.
*   `--start-frame` / `--end-frame`: Process a specific video segment.

### Configuration

You can tweak the algorithms in `main.py` by modifying the global variables at the top of the file:

*   **`feature_extractor`**: Set to `FeatureExtractorType.SIFT` for best accuracy/performance on Jetson (requires VPI build).
*   **`registration_mode`**: `"homography"` (slower, more robust) or `"translation"` (faster, simpler).
*   **`use_cuda`**: Set to `True` to enable GPU paths.

## Troubleshooting

**"Failed to create VPI context" error:**
*   Ensure you are running on a Jetson device with JetPack installed.
*   Verify VPI installation: `dpkg -l | grep vpi`
*   Rebuild the extensions: `rm *.so && python modules/setup_translation_gpu_cpp.py build_ext --inplace`

**Performance is slow:**
*   Ensure `use_cuda = True` in `main.py`.
*   Check that the C++ extensions were built successfully. If the build fails, the system falls back to Python implementations which are significantly slower.
