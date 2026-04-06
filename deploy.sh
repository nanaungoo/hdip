#!/bin/bash
set -e

echo "Building host orchestrator..."
cargo build --release -p orchestrator

echo "Building Android worker (cross-compile)..."
# Note: This requires cross installed and docker running
# cross build --release -p worker --target aarch64-linux-android

echo "Setting up ADB..."
adb forward tcp:31337 tcp:31337

# Only push if build succeeded
if [ -f target/aarch64-linux-android/release/worker ]; then
    echo "Pushing worker to device..."
    adb push target/aarch64-linux-android/release/worker /data/local/tmp/
    adb shell chmod +x /data/local/tmp/worker
    echo "Deployment complete."
else
    echo "Warning: aarch64 binary not found. Skipping push."
    echo "To build it, run: cross build --release -p worker --target aarch64-linux-android"
fi
