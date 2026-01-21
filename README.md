# ATR-VMD: Automatic Target Recognition & Video Motion Detection

This repository implements a robust Video Motion Detection (VMD) and Automatic Target Recognition (ATR) pipeline designed to detect and track moving objects from a moving camera (e.g., drone, gimbal). It stabilizes the video stream by registering frames to a reference, allowing for effective background subtraction even when the camera is in motion.

## Features

- **Video Stabilization/Registration**:
  - **Translation Mode**: Fast FFT-based Phase Correlation for 2D shifts.
  - **Homography Mode**: Feature-based (ORB, FAST, SIFT, etc.) perspective alignment for complex camera motion (rotation, zoom).
- **Moving Object Detection**:
  - Motion compensation allows the use of standard Background Subtraction (MOG2).
  - Frame differencing for transient motion cues.
  - Filtering by object size and aspect ratio.
- **Tracking**:
  - Kalman Filter for state estimation.
  - IoU (Intersection over Union) matching with EMA-based area gating to reduce identity switches.
- **Hardware Acceleration**:
  - Optional C++ extensions with CUDA support for GPU-accelerated registration and detection.

## Installation

### Prerequisites

- Python 3.8+
- OpenCV (with Contrib modules recommended)

### Python Dependencies

Install the required Python packages:

```bash
pip install numpy opencv-contrib-python tqdm
```

### Optional: GPU Acceleration (C++ Extensions)

For maximum performance, especially with high-resolution video, you can compile the C++ extensions. This requires:
- A C++17 compatible compiler (e.g., GCC 7+).
- OpenCV installed with CUDA support.
- `pybind11` Python package.

1. Install build requirements:
   ```bash
   pip install pybind11 setuptools
   ```

2. Build the extensions in-place:
   ```bash
   cd modules
   python setup_translation_gpu_cpp.py build_ext --inplace
   cd ..
   ```

## Usage

The main entry point is `main.py`. You can process a video file or a directory of images.

### Basic Command

```bash
python main.py --data-path /path/to/video.mp4 --out-dir /path/to/results
```

### Arguments

- `--data-path`: Path to the input video file or a directory containing image frames.
- `--out-dir`: Directory where results (processed video, debug frames) will be saved.
- `--start-frame`: Frame index to start processing from (default: 0).
- `--end-frame`: Frame index to stop at (default: -1 for end of video).
- `--fps`: Frame rate override (useful if input is a folder of images).

### Output

The script generates a folder in `out-dir` containing:
- `tracked_<video_name>.mp4`: The final output video with bounding boxes and IDs.
- `frames_<video_name>/`: Individual processed frames.
- `mog2_masks_<video_name>/`: Raw background subtraction masks.
- `bb_masks_<video_name>/`: Visualization of detected bounding boxes.
- Logs for re-anchoring and registration stats.

## How It Works

1. **Registration**:
   The system maintains a "Reference Frame". For every incoming frame, it calculates the geometric transformation (Translation or Homography) needed to align it with the Reference. This cancels out the global camera motion.

2. **Detection**:
   Once aligned, the current frame is compared to the background model (maintained by a MOG2 subtractor) and the previous frame. Moving objects appear as foreground anomalies. Noise is filtered out based on area and shape constraints.

3. **Tracking**:
   Detections are fed into a Kalman Filter tracker.
   - **Prediction**: The filter predicts where existing objects should be.
   - **Matching**: New detections are matched to predicted tracks using IoU. An Exponential Moving Average (EMA) of the object's area is used as a gate to ensure we don't match a small object to a large one (or vice versa) simply because they overlap.
   - **Update**: Matched tracks are updated; unmatched detections start new tracks.

4. **Re-anchoring**:
   If the camera moves too far from the original reference (or after a set number of frames), the system "re-anchors," setting the current frame as the new Reference. This prevents the alignment from degrading over time due to perspective changes or accumulating errors.
