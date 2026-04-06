# Heterogeneous Distributed LLM Inference System
## Complete Implementation Plan
**Android Phone as USB-Attached AI Coprocessor**
**Stack: Rust + Cargo + Android NDK + ADB + Petals**

---

## 1. SYSTEM OVERVIEW

This system implements a two-node heterogeneous distributed inference cluster using pipeline-parallel transformer execution. An x86_64 Rust orchestrator on a host PC and an aarch64-linux-android Rust worker on an Android phone communicate via ADB-tunneled TCP transport, jointly running quantized LLMs that exceed either device's standalone memory capacity.

### 1.1 Architecture

```
HOST MACHINE (x86_64-unknown-linux-gnu)
  [Orchestrator Node]
   - tokio async runtime
   - candle-core (CUDA/AVX2)
   - Transformer layers [0..N/2]
   - ADB port forwarder tcp:31337
        |
        | USB 3.0 (5Gbps)
        | ADB forward tcp:31337
        | safetensors hidden state transfer
        |
ANDROID DEVICE (aarch64-linux-android)
  [Worker Node - Termux/ADB Shell]
   - ARM64 ELF (cross-compiled NDK)
   - candle-core (NNAPI/NEON)
   - Transformer layers [N/2..N]
   - Adreno/Mali GPU acceleration
```

### 1.2 Core CS Concepts Applied

| CS Concept | Implementation |
|---|---|
| Model Parallelism | Transformer layers split across devices |
| Pipeline Parallelism | Hidden states streamed layer-by-layer |
| Distributed Computing | Two-node heterogeneous compute cluster |
| IPC | TCP socket over ADB USB tunnel |
| Serialization | safetensors + bincode for tensor transfer |
| Async I/O | tokio non-blocking runtime on both nodes |
| Memory Management | Zero-copy tensor views via Rust ownership |
| Quantization | Q4_K_M GGUF reduces memory footprint ~75% |

---

## 2. PRE-EXECUTION SYSTEM ASSESSMENT

### 2.1 Host Machine Specifications

**CPU Requirements**
| Spec | Minimum | Recommended |
|---|---|---|
| Architecture | x86_64 | x86_64 (AVX2 support) |
| Core count | 4 cores | 8+ cores |
| Clock speed | 2.5GHz | 3.5GHz+ |
| SIMD support | SSE4.2 | AVX2 / AVX512 |

**RAM Requirements**
| Spec | Minimum | Recommended |
|---|---|---|
| Capacity | 8GB | 16GB+ |
| Type | DDR4 | DDR5 |
| Available for inference | 5.5GB | 10GB+ |

**GPU (Optional but Recommended)**
| Spec | Details |
|---|---|
| Brand | NVIDIA (CUDA) preferred |
| VRAM | 6GB+ for CUDA offloading |
| CUDA version | 11.8 or 12.x (candle-core compatible) |

**Storage**
| Spec | Details |
|---|---|
| Type | NVMe SSD recommended |
| Available space | 20GB+ (GGUF models 4-8GB each) |
| Read speed | 500MB/s+ for fast model loading |

**Operating System**
| Spec | Details |
|---|---|
| OS | Ubuntu 22.04 / 24.04 recommended |
| Kernel | 5.15+ for stable ADB USB support |
| glibc | 2.31+ for Rust binary compatibility |

---

### 2.2 Android Device Specifications

**SoC Recommendations**
| Brand | Model | GPU | Rating |
|---|---|---|---|
| Qualcomm | Snapdragon 8 Gen 3 | Adreno 750 | Optimal |
| Qualcomm | Snapdragon 8 Gen 2 | Adreno 740 | Excellent |
| Qualcomm | Snapdragon 7s Gen 2 | Adreno 710 | Good |
| MediaTek | Dimensity 9300 | Immortalis G720 | Excellent |

**RAM Requirements**
| RAM | Type | Usable | Max Model |
|---|---|---|---|
| 6GB | LPDDR4X | ~3.5GB | Mistral 7B Q4 |
| 8GB | LPDDR5 | ~5.5GB | Llama3 8B Q4 |
| 12GB | LPDDR5 | ~9.5GB | Llama3 13B Q4 |
| 16GB | LPDDR5X | ~13.5GB | 30B Q4 possible |

**Android Version Requirements**
| Requirement | Minimum | Recommended |
|---|---|---|
| Android version | 8.1 (API 27) | Android 13 (API 33) |
| NNAPI | API Level 27 | API Level 31+ |
| Vulkan | 1.1 | 1.3 |

---

### 2.3 USB Connection

| USB Standard | Bandwidth | Latency | Status |
|---|---|---|---|
| USB 2.0 | 480 Mbps | ~5ms | Not recommended |
| USB 3.0 | 5 Gbps | ~1ms | Recommended minimum |
| USB 3.1 | 10 Gbps | <1ms | Optimal |

---

### 2.4 Recommended Device Combinations

| Tier | Host | Android Phone | Target Model |
|---|---|---|---|
| Budget | Any Linux PC, 8GB RAM | Snapdragon 7s Gen 2, 8GB | Mistral 7B Q4 |
| Mid-Range | Ryzen 5, 16GB, RTX 3060 | Snapdragon 8 Gen 2, 12GB | Llama3 13B Q4 |
| Optimal | Ryzen 9, 32GB, RTX 4090 | Snapdragon 8 Gen 3, 16GB | Llama3 30B Q4 |

---

## 3. SOFTWARE ENVIRONMENT SETUP

### 3.1 Host Machine Setup

```bash
# Install Rust toolchain
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
rustup toolchain install stable
rustup target add aarch64-linux-android

# Install cross-rs
cargo install cross --git https://github.com/cross-rs/cross

# Install ADB
sudo apt install android-tools-adb    # Linux
winget install Google.PlatformTools   # Windows

# Install Android NDK r26
export ANDROID_NDK_HOME=/path/to/ndk/r26
```

### 3.2 Android Device Setup

1. Settings > About Phone > tap Build Number 7 times
2. Settings > Developer Options > Enable USB Debugging
3. Settings > Developer Options > Stay Awake (while charging)
4. Settings > Battery > Disable optimization for Termux

```bash
# Install Termux from F-Droid, then:
pkg update && pkg upgrade
pkg install rust python git clang
```

### 3.3 Verify ADB Connection

```bash
adb devices                    # should list your device
adb forward tcp:31337 tcp:31337
adb shell uname -m             # should output: aarch64
```

---

## 4. CARGO WORKSPACE STRUCTURE

### 4.1 Project Layout

```
llm-distributed/
├── Cargo.toml              <- workspace root
├── Cross.toml              <- NDK cross-compile config
├── crates/
│   ├── orchestrator/       <- host node (x86_64)
│   ├── worker/             <- android node (aarch64)
│   ├── inference-core/     <- shared transformer logic
│   ├── transport/          <- ADB TCP protocol
│   └── model-shard/        <- GGUF shard management
```

### 4.2 Workspace Cargo.toml

```toml
[workspace]
members = [
    "crates/orchestrator",
    "crates/worker",
    "crates/inference-core",
    "crates/transport",
    "crates/model-shard",
]
resolver = "2"

[workspace.dependencies]
tokio       = { version = "1.37", features = ["full"] }
candle-core = "0.6"
safetensors = "0.4"
serde       = { version = "1.0", features = ["derive"] }
bincode     = "2.0"
anyhow      = "1.0"
```

### 4.3 Feature Flag Strategy

| Feature | Target | Purpose |
|---|---|---|
| cuda | x86_64 host only | NVIDIA GPU acceleration |
| nnapi | Android only | Adreno/Mali GPU via NNAPI |
| neon | ARM Android | ARM SIMD matrix ops |
| avx2 | x86_64 host | x86 SIMD acceleration |

### 4.4 Cross.toml

```toml
[build.env]
passthrough = [
    "ANDROID_NDK_HOME",
    "CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER",
]

[target.aarch64-linux-android]
image = "ghcr.io/cross-rs/aarch64-linux-android:edge"
pre-build = [
    "apt-get install -y libclang-dev",
]
```

---

## 5. INFERENCE PIPELINE IMPLEMENTATION

### 5.1 Core Rust Abstractions

```rust
trait InferenceNode: Send + Sync {
    async fn forward(
        &self,
        hidden_states: Tensor,
        layer_range: Range<usize>,
        attention_mask: Option<Tensor>,
    ) -> Result<Tensor, InferenceError>;
}

struct ADBTransport {
    stream: TcpStream,
    codec: LengthDelimitedCodec,
    serializer: SafetensorsCodec,
}

struct ShardConfig {
    host_layers:   Range<usize>,   // [0..N/2]   x86_64
    worker_layers: Range<usize>,   // [N/2..N]   aarch64
    quantization:  QuantType,      // Q4_K_M
}
```

### 5.2 Data Flow

```
Input Prompt (tokenized)
  |
[HOST x86_64]
  Embedding lookup
  Transformer layers 0..N/2
  Hidden state: Tensor[batch, seq, d_model]
  | serialize (safetensors/bincode)
  | ADB tcp:31337 (USB 3.0 ~5Gbps)
[ANDROID aarch64]
  Deserialize hidden state
  NNAPI dispatch -> Adreno GPU
  Transformer layers N/2..N
  Return logits upstream
[HOST]
  Decode logits -> output token
  Autoregressive loop (next token)
```

### 5.3 Memory Allocation Plan

| Resource | Host (x86_64) | Android (aarch64) |
|---|---|---|
| Total RAM | 8GB | 8GB |
| OS overhead | ~2GB | ~2.5GB |
| Model shard | ~2GB | ~2GB |
| KV Cache | ~2GB | ~1GB |
| Activations | ~2GB | ~2.5GB |
| Combined capacity | ~8GB equivalent model | e.g. Llama3 13B Q4 |

---

## 6. BUILD AND DEPLOYMENT

### 6.1 Build Commands

```bash
# Build host orchestrator
cargo build --release -p orchestrator --features cuda

# Cross-compile worker for Android ARM64
cross build \
  --release -p worker \
  --target aarch64-linux-android \
  --features nnapi,neon
```

### 6.2 Deployment Steps

```bash
# Step 1: Deploy binary to device
adb push target/aarch64-linux-android/release/worker \
        /data/local/tmp/
adb shell chmod +x /data/local/tmp/worker

# Step 2: Establish ADB tunnel
adb forward tcp:31337 tcp:31337

# Step 3: Launch worker node on phone
adb shell /data/local/tmp/worker \
  --layers 20..40 \
  --port 31337 \
  --backend nnapi

# Step 4: Launch host orchestrator
cargo run --release -p orchestrator \
  --features cuda \
  -- --layers 0..20 \
     --worker-addr 127.0.0.1:31337
```

---

## 7. PERFORMANCE ANALYSIS

### 7.1 Transport Performance

| Connection | Bandwidth | Latency | 50MB Transfer | Overhead |
|---|---|---|---|---|
| USB 3.0 | 5 Gbps | ~1ms | ~80ms | ~15% |
| USB 3.1 | 10 Gbps | <1ms | ~40ms | ~8% |
| Wi-Fi 802.11ac | 600 Mbps | ~15ms | ~670ms | ~55% |

### 7.2 Quantization Impact

| Format | Size (7B) | RAM Required | Quality |
|---|---|---|---|
| FP16 | 14GB | 14GB+ | Minimal loss |
| Q8_0 | 7GB | 7GB+ | Very low loss |
| Q4_K_M | 4.1GB | 4.5GB+ | Acceptable |

---

## 8. RISK FACTORS

| Risk | Check | Mitigation |
|---|---|---|
| Phone SoC OpenCL support | adb shell dumpsys | Use NNAPI fallback |
| ADB USB stability | Test sustained transfer | Update kernel/USB drivers |
| Android killing Termux | Check battery settings | Disable battery optimization |
| Thermal throttling | Run benchmark first | Add cooling, keep charging |

---

## 9. EXECUTION CHECKLIST

- [ ] Host CPU supports AVX2?
- [ ] Host has 8GB+ RAM available?
- [ ] Android API level 27+? (`adb shell getprop ro.build.version.sdk`)
- [ ] USB 3.0+ cable and port confirmed?
- [ ] USB Debugging enabled on phone?
- [ ] Vulkan 1.1+ supported?
- [ ] Rust 1.77+ installed on host?
- [ ] Docker available for cross-rs?
- [ ] Android NDK r26 installed?
- [ ] Phone charging during inference?
- [ ] Battery optimization disabled for Termux?
- [ ] 20GB+ storage available for model files?

---

## 10. SYSTEM DEFINITION

This system is a **two-node heterogeneous distributed inference cluster** implementing **pipeline-parallel transformer execution**, where an `x86_64` Rust orchestrator and an `aarch64-linux-android` Rust worker — compiled from a single **Cargo workspace resolver v2** using `cross-rs` NDK toolchain — communicate via **ADB-tunneled TCP transport**, serialize intermediate tensor activations using `safetensors`, and independently accelerate matrix operations through architecture-native backends (CUDA/AVX2 on host, NNAPI/Vulkan/NEON on Android), effectively forming a **USB-attached heterogeneous AI coprocessor** capable of running quantized LLMs exceeding either device's standalone memory capacity.
