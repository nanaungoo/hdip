# Heterogeneous Distributed LLM Inference System (HDIP)
## User Guide: Professional CLI Workflow

This guide provides instructions to run the distributed inference cluster using the `hdip` professional CLI.

---

## 1. Prerequisites

### Host Machine (Linux)
- **Rust Toolchain:** 1.77+ installed via `rustup`.
- **ADB:** `android-tools-adb` installed.
- **Docker:** Required for `cross-rs` (Android cross-compilation).
- **Hardware:** CPU with AVX2 support.

### Android Device
- **Developer Options:** USB Debugging enabled.
- **App:** Termux installed (from F-Droid).

---

## 2. Initial Setup

### Step 1: Spec Collection
Verify your hardware and generate the baseline configuration:
```bash
cd spec-collector
cargo run
```

### Step 2: Android Device Setup
Connect your phone and run the automated environment setup:
```bash
adb push termux_setup.sh /data/local/tmp/
adb shell sh /data/local/tmp/termux_setup.sh
```

### Step 3: CLI Initialization
Initialize the professional CLI to create standard XDG configuration paths:
```bash
# Creates config in ~/.config/hdip/ (or OS equivalent)
cargo run --release -p hdip-cli -- init
```
For sensitive credentials (e.g., API tokens), create a `.env` file in the project root:
```bash
echo "API_TOKEN=your_secure_token" > .env
```

---

## 3. Build and Deployment

### Step 4: Compile the Workspace
```bash
# Build the Host CLI
cargo build --release -p hdip-cli

# Cross-compile the Android Worker
cross build --release -p worker --target aarch64-linux-android
```

### Step 5: Deploy to Phone
Establish the ADB tunnel and push the optimized worker binary:
```bash
./deploy.sh
```

---

## 4. Running Inference

### Step 6: Start the Worker (Phone)
```bash
adb shell /data/local/tmp/worker --layers 20..40 --listen-addr 0.0.0.0:31337
```

### Step 7: Start the Orchestrator (PC)
Use the professional CLI to launch the inference session:
```bash
# Standard output
cargo run --release -p hdip-cli -- run --model llama3-8b --layers 20

# JSON output for downstream processing
cargo run --release -p hdip-cli -- --json run --model llama3-8b
```

---

## 5. Advanced Features

### Professional UX
- **Global Flags:** Use `--verbose` for detailed debug info or `--json` for machine-readable output.
- **Progress:** All long-running operations use `indicatif` progress bars for real-time feedback.
- **TTY Awareness:** The CLI automatically detects if output is being piped and strips colors/tables accordingly.

### Logging & Persistence
- **Logs:** Application logs are directed to your local cache directory (e.g., `~/.cache/hdip/hdip.log`) rather than cluttering the terminal.
- **Config:** Manage persistent settings in `~/.config/hdip/default_config.toml`.

---

## 6. Troubleshooting

- **Check Logs:** View `~/.cache/hdip/hdip.log` for detailed error traces.
- **ADB Tunnel:** Verify the tunnel with `adb forward --list`.
- **Environment:** Ensure `.env` is loaded if you encounter authentication errors.
