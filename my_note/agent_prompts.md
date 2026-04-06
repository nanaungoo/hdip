# AI Agent Prompt Guide
## Heterogeneous Distributed LLM Inference System
**Ready-to-Copy Prompts for Each Phase**

---

## HOW TO USE THIS GUIDE

1. Complete each phase **in order**
2. Copy the prompt → paste into Gemini CLI yolo mode
3. Paste the **output result** into the next phase prompt where indicated
4. Always include `implementation_plan.md` as context reference

```bash
# Run each phase like this:
gemini --yolo "$(cat phase1_prompt.txt)"

# Or paste directly:
gemini --yolo
> [paste prompt here]
```

---

## PHASE OVERVIEW

| Phase | Input | Output |
|---|---|---|
| 1 - Spec Collection | Hardware + implementation_plan.md | specs.json + cargo_features.txt |
| 2 - Core Programming | specs.json + implementation_plan.md | Working Rust source files |
| 3 - Cargo Workspace | specs.json + Phase 2 source code | Full workspace + deploy scripts |

---

# PHASE 1: Specification Collection Tool

**GOAL:** Auto-detect all hardware specs from host machine and Android device via ADB. Output JSON report with recommended Cargo feature flags.

## Agent Role Setup

```
You are a senior Rust + Android systems engineer.
Your job is Phase 1 of a 3-phase project.
Reference document: implementation_plan.md (attached)

This is a heterogeneous distributed LLM inference system
running across a host PC (x86_64) and Android phone (aarch64)
connected via ADB USB tunnel.
```

## Task Instructions

```
BUILD a specification collection tool in Rust that:

HOST MACHINE DETECTION:
- CPU: architecture, core count, AVX2/AVX512 support
- RAM: total capacity, type (DDR4/DDR5), available memory
- GPU: NVIDIA/AMD presence, CUDA version if available
- USB: detect USB 3.0/3.1/4.0 port availability
- OS: Linux distro, kernel version, glibc version
- Rust: toolchain version, installed targets

ANDROID DEVICE DETECTION (via ADB commands):
- SoC: chipset model, CPU architecture, core config
- GPU: Adreno/Mali model, OpenCL/Vulkan support
- RAM: total, type (LPDDR4X/LPDDR5), available
- Android API level (minimum 27 required)
- NNAPI version support
- USB speed negotiated
- ADB version

CALCULATION OUTPUT:
- Recommended layer shard split ratio (host:phone)
- Maximum model size that fits combined RAM
- Recommended model: Mistral 7B / Llama3 8B / 13B
- Cargo feature flags for this exact hardware

OUTPUT FORMAT: JSON report saved as specs.json
ALSO output: cargo_features.txt with exact feature flags
```

## Expected Output Format

```json
{
  "host": {
    "cpu": { "arch": "x86_64", "cores": 8, "avx2": true },
    "ram_gb": 16,
    "gpu": { "brand": "NVIDIA", "cuda": "12.1", "vram_gb": 8 },
    "usb": "3.1",
    "cargo_features": ["cuda", "avx2"]
  },
  "android": {
    "soc": "Snapdragon 8 Gen 2",
    "gpu": "Adreno 740",
    "ram_gb": 8,
    "api_level": 33,
    "vulkan": "1.3",
    "nnapi": true,
    "cargo_features": ["nnapi", "neon"]
  },
  "recommended_model": "Llama3-8B-Q4_K_M",
  "layer_split": { "host": "0..20", "android": "20..40" },
  "usb_bandwidth_gbps": 5.0
}
```

> **AFTER PHASE 1:** Save `specs.json`. Paste it into Phase 2 and Phase 3 prompts. Do not proceed until specs are verified.

---

# PHASE 2: Core System Programming

**GOAL:** Build the core distributed inference pipeline using the Implementation Plan as source. Start with single working file. Only split into modules after it works.

## Agent Role Setup

```
You are a senior Rust systems engineer specializing in
distributed computing and ML inference pipelines.
Your job is Phase 2 of a 3-phase project.

Reference document: implementation_plan.md (attached)
Hardware specs: [PASTE specs.json content from Phase 1 here]
```

## Context

```
SYSTEM: Heterogeneous distributed LLM inference pipeline
HOST: x86_64 Linux [fill from Phase 1 JSON]
ANDROID: aarch64 [fill from Phase 1 JSON]
TRANSPORT: ADB TCP tunnel port 31337 via USB
MODEL: [fill from Phase 1 recommended_model]
LAYER SPLIT: Host [fill], Android [fill from Phase 1]
```

## Build Instructions

```
STEP 1 - Single file prototype first:
Build main.rs with ALL logic in one file:
  - Transformer layer sharding logic
  - Tensor serialization (safetensors crate)
  - tokio async TCP transport (port 31337)
  - Host backend: [cuda OR avx2 from Phase 1]
  - Android backend: [nnapi OR neon from Phase 1]
  - Autoregressive inference loop
  - Error handling with anyhow crate

STEP 2 - Test on single machine:
  - Simulate both host and worker on localhost
  - Verify tensor serialization round-trip
  - Confirm layer shard boundaries correct

STEP 3 - Only after tests pass:
  - Split into: orchestrator.rs, worker.rs,
    transport.rs, inference.rs, shard.rs

CRATES TO USE (from implementation_plan.md Section 4):
  candle-core = "0.6"
  safetensors = "0.4"
  tokio = { version = "1.37", features = ["full"] }
  serde + bincode = "2.0"
  anyhow = "1.0"
  mistralrs (for inference engine)

IF ERRORS OCCUR:
  - Show exact error message
  - Explain cause in simple terms
  - Provide fix with explanation
```

## Verification Checklist (Agent Must Confirm)

```
Before completing Phase 2, confirm:
[ ] cargo build completes without errors
[ ] localhost simulation runs successfully
[ ] tensor serialization tested (send/receive)
[ ] layer shard split matches Phase 1 values
[ ] error handling covers: connection loss,
    serialization failure, OOM conditions
```

> **AFTER PHASE 2:** Save ALL source files. Paste working code into Phase 3 prompt. Do not proceed until `cargo build` passes and localhost test works.

---

# PHASE 3: Cargo Workspace Integration

**GOAL:** Take working Phase 2 code and restructure into production Cargo workspace with cross-rs Android compilation, ADB deployment scripts, and Termux setup. Feature flags must match Phase 1 specs exactly.

## Agent Role Setup

```
You are a Cargo workspace specialist with expertise in
cross-compilation for Android NDK targets.
Your job is Phase 3 of a 3-phase project.

Reference document: implementation_plan.md (attached)
Hardware specs: [PASTE specs.json from Phase 1]
Working source code: [PASTE Phase 2 code files]
```

## Workspace Structure Instructions

```
CREATE Cargo workspace exactly as in
implementation_plan.md Section 4:

llm-distributed/
  Cargo.toml          <- workspace root resolver="2"
  Cross.toml          <- NDK aarch64-linux-android
  crates/
    orchestrator/     <- host node x86_64
    worker/           <- android node aarch64
    inference-core/   <- shared transformer logic
    transport/        <- ADB TCP protocol
    model-shard/      <- GGUF shard management
```

## Feature Flag Configuration

```
USE EXACT feature flags from Phase 1 specs.json:

Host features:    [paste host.cargo_features from Phase 1]
Android features: [paste android.cargo_features from Phase 1]

Example if Phase 1 output was:
  host.cargo_features: ["cuda", "avx2"]
  android.cargo_features: ["nnapi", "neon"]

Then configure:
  orchestrator/Cargo.toml -> features = [cuda, avx2]
  worker/Cargo.toml       -> features = [nnapi, neon]

NEVER enable cuda on Android target
NEVER enable nnapi on host target
```

## Deployment Scripts Required

```
CREATE these scripts:

build.sh:
  cargo build --release -p orchestrator
  cross build --release -p worker
    --target aarch64-linux-android

deploy.sh:
  adb push worker binary to /data/local/tmp/
  adb forward tcp:31337 tcp:31337
  adb shell chmod +x /data/local/tmp/worker

run.sh:
  adb shell worker --layers [from Phase 1] --port 31337
  cargo run -p orchestrator -- --worker 127.0.0.1:31337

termux_setup.sh (runs ON phone via adb shell):
  pkg update
  pkg install rust python git clang
  Disable battery optimization instructions
```

## Final Verification Checklist

```
[ ] cargo build --workspace passes
[ ] cross build aarch64-linux-android passes
[ ] cargo clippy --workspace no warnings
[ ] cargo fmt --check passes
[ ] deploy.sh tested: adb push successful
[ ] adb forward tcp:31337 working
[ ] worker starts on device without crash
[ ] orchestrator connects to worker
[ ] test prompt returns output token
```

> **FINAL CHECK:** If any step fails, return to Phase 1 specs to verify hardware assumptions. Most failures are caused by wrong feature flags or incorrect layer shard sizes.

---

# QUICK REFERENCE

## Gemini CLI Commands

```bash
# Phase 1
gemini --yolo "Read implementation_plan.md and build
the Phase 1 spec collection tool exactly as described"

# Phase 2
gemini --yolo "Read implementation_plan.md and specs.json.
Build Phase 2 core inference system as described"

# Phase 3
gemini --yolo "Read implementation_plan.md, specs.json,
and all source files. Build Phase 3 Cargo workspace"
```

## Progress Update Format (for Claude chat)

When reporting progress back to Claude, use:

```
PHASE: [1/2/3]
STATUS: [done/stuck/error]
ISSUE: [one line description]
OUTPUT: [paste key result or error message]
```

## Key Rules

- Always attach `implementation_plan.md` to every agent session
- Never skip phase order: Specs → Code → Cargo
- Always paste previous phase output into next phase prompt
- Test on localhost before deploying to Android
- Keep phone charging during all inference work
