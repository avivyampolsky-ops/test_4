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
echo "      - Mounting results and data folders"
echo "      - Using --runtime nvidia (Access to GPU/VPI)"
echo "      - Starting interactive shell (bash)"

# Create a directory for results if it doesn't exist to mount it safely
mkdir -p results
mkdir -p data

# We run the image interactively (-it).
# We map host directories to container directories for persistence.
# We map the current source code directory to /app so changes on host reflected immediately (optional, but good for dev).
# Using --network host is convenient for some dev tools.

sudo docker run --runtime nvidia -it --rm \
    --network host \
    -v "$(pwd):/app" \
    -v "$(pwd)/results:/app/results" \
    -v "$(pwd)/data:/app/data" \
    $IMAGE_NAME

echo "========================================"
echo "Container finished."
