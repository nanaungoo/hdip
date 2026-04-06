# HDIP GUI User Guide

This guide explains how to use the **HDIP GUI Orchestrator** to monitor and manage your distributed inference system on Ubuntu.

## 1. Prerequisites (Ubuntu)

Before running the GUI, ensure you have the necessary system libraries for native graphics and window management:

```bash
sudo apt-get update
sudo apt-get install -y libwayland-dev libx11-dev libxcursor-dev \
libxext-dev libxfixes-dev libxi-dev libxinerama-dev libxrandr-dev \
libxrender-dev libxss-dev libxtst-dev libpango1.0-dev libatk1.0-dev \
libgdk-pixbuf2.0-dev libcairo2-dev libglib2.0-dev libgtk-3-dev
```

## 2. Running the System

To see the full features (monitoring + visualization), follow these steps in separate terminals:

### Step A: Start the Worker
The worker now includes telemetry sensors to report its health (CPU/Memory).
```bash
cargo run -p worker -- --listen-addr 0.0.0.0:31337
```

### Step B: Launch the GUI
Run the native Ubuntu GUI application:
```bash
cargo run -p hdip-gui
```

### Step C: Trigger Inference
To see the **Inference Flow Visualization** (the moving pulses), run the orchestrator to send a test tensor:
```bash
cargo run -p orchestrator
```

## 3. GUI Features

### 📡 Control Panel (Left)
- **Worker Address**: Enter the IP and port of your worker (default: `127.0.0.1:31337`).
- **Connect & Monitor**: Initializes the connection and starts receiving health metrics.
- **Status Indicator**: Shows if the orchestrator is "Connecting", "Connected", or has an "Error".

### 📊 Real-time Monitoring (Center)
- **CPU Usage**: A live progress bar showing the worker's current CPU load.
- **Memory**: Current memory usage in MB.
- **Active Tasks**: Number of concurrent inference tasks being handled by the worker.

### 🌊 Flow Visualization
- **Pulse Animation**: When the worker processes a tensor and sends a response, a blue pulse moves across the screen from the "Orchestrator" to the "Worker" nodes.
- **Auto-Repaint**: The visualization animates in real-time to reflect system activity.

## 4. Troubleshooting
- **Connection Refused**: Ensure the worker is started *before* clicking "Connect" in the GUI.
- **Black Screen/No Window**: Ensure your Ubuntu display server (X11 or Wayland) is active and the dependencies from Step 1 are installed.
