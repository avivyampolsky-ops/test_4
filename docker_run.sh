#!/bin/bash
set -e

IMAGE_NAME="atr-vmd-jetson"

echo "========================================"
echo "   ATR-VMD Jetson Docker Setup"
echo "========================================"

# 1. Build the Docker Image
echo "[1/2] Building Docker image '${IMAGE_NAME}'..."
echo "      (This may take a while the first time)"
sudo docker build -t $IMAGE_NAME -f Dockerfile.jetson .

# 2. Run the Container
echo "[2/2] Running container..."
echo "      - Mounting current directory to /app/output (for results)"
echo "      - Using --runtime nvidia (Access to GPU/VPI)"

# Create a directory for results if it doesn't exist to mount it safely
mkdir -p results

# We mount the current directory so you can edit files on host if needed,
# BUT the Dockerfile copied code into /app.
# To keep it simple: we run the image we just built.
# We map ./results on host to /app/results in container so output is saved.
# We also pass through any arguments given to this script (e.g. --data-path)

sudo docker run --runtime nvidia -it --rm \
    --network host \
    -v "$(pwd)/results:/app/results" \
    -v "$(pwd)/data:/app/data" \
    $IMAGE_NAME "$@"

echo "========================================"
echo "Container finished."
