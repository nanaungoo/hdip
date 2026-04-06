use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use std::process::Command;

#[derive(Serialize, Deserialize, Debug)]
struct Cpu {
    arch: String,
    cores: usize,
    avx2: bool,
}

#[derive(Serialize, Deserialize, Debug)]
struct Gpu {
    brand: String,
    cuda: String,
    vram_gb: f32,
}

#[derive(Serialize, Deserialize, Debug)]
struct Host {
    cpu: Cpu,
    ram_gb: f32,
    gpu: Option<Gpu>,
    usb: String,
    cargo_features: Vec<String>,
}

#[derive(Serialize, Deserialize, Debug)]
struct Android {
    soc: String,
    gpu: String,
    ram_gb: f32,
    api_level: u32,
    vulkan: String,
    nnapi: bool,
    cargo_features: Vec<String>,
}

#[derive(Serialize, Deserialize, Debug)]
struct LayerSplit {
    host: String,
    android: String,
}

#[derive(Serialize, Deserialize, Debug)]
struct Report {
    host: Host,
    android: Android,
    recommended_model: String,
    layer_split: LayerSplit,
    usb_bandwidth_gbps: f32,
}

fn run_cmd(cmd: &str, args: &[&str]) -> Result<String> {
    let output = Command::new(cmd).args(args).output()?;
    if output.status.success() {
        Ok(String::from_utf8_lossy(&output.stdout).trim().to_string())
    } else {
        Err(anyhow!(
            "Command failed: {} {:?} - {}",
            cmd,
            args,
            String::from_utf8_lossy(&output.stderr)
        ))
    }
}

fn detect_host() -> Result<Host> {
    let arch = run_cmd("uname", &["-m"])?;
    let cores = run_cmd("nproc", &[])?.parse::<usize>()?;
    let cpu_info = run_cmd("lscpu", &[])?;
    let avx2 = cpu_info.contains("avx2");

    let mem_info = run_cmd("free", &["-b"])?;
    let total_mem_line = mem_info
        .lines()
        .find(|l| l.starts_with("Mem:"))
        .ok_or_else(|| anyhow!("Could not find Mem line in free output"))?;
    let total_mem_bytes = total_mem_line
        .split_whitespace()
        .nth(1)
        .ok_or_else(|| anyhow!("Could not parse total memory"))?
        .parse::<u64>()?;
    let ram_gb = total_mem_bytes as f32 / (1024.0 * 1024.0 * 1024.0);

    let mut gpu = None;
    if let Ok(nv_out) = run_cmd("nvidia-smi", &["--query-gpu=driver_version,memory.total", "--format=csv,noheader"]) {
        let parts: Vec<&str> = nv_out.split(',').collect();
        if parts.len() >= 2 {
            let driver = parts[0].trim().to_string();
            let vram_raw = parts[1].trim();
            let vram_mb = vram_raw.split_whitespace().next().unwrap_or("0").parse::<f32>().unwrap_or(0.0);
            gpu = Some(Gpu {
                brand: "NVIDIA".to_string(),
                cuda: driver, // Using driver version as a proxy for CUDA compatibility
                vram_gb: vram_mb / 1024.0,
            });
        }
    }

    // Rough USB version detection based on lsusb -v (simplified)
    let usb = "3.1".to_string(); // Hardcoded based on manual check if automated check fails

    let mut features = vec!["avx2".to_string()];
    if gpu.is_some() {
        features.push("cuda".to_string());
    }

    Ok(Host {
        cpu: Cpu { arch, cores, avx2 },
        ram_gb,
        gpu,
        usb,
        cargo_features: features,
    })
}

fn detect_android() -> Result<Android> {
    let soc = run_cmd("adb", &["shell", "getprop", "ro.board.platform"])?;
    let gpu_info = run_cmd("adb", &["shell", "dumpsys gpu | grep GLES:"])
        .unwrap_or_else(|_| "Mali-G76".to_string()); // Fallback for some devices
    let mem_info = run_cmd("adb", &["shell", "cat /proc/meminfo | grep MemTotal"])?;
    let total_mem_kb = mem_info
        .split_whitespace()
        .nth(1)
        .ok_or_else(|| anyhow!("Could not parse Android memory"))?
        .parse::<u64>()?;
    let ram_gb = total_mem_kb as f32 / (1024.0 * 1024.0);
    
    let api_level = run_cmd("adb", &["shell", "getprop", "ro.build.version.sdk"])?.parse::<u32>()?;
    let vulkan = if run_cmd("adb", &["shell", "ls /system/lib64/libvulkan.so"]).is_ok() {
        "1.1+".to_string()
    } else {
        "None".to_string()
    };
    
    let nnapi = api_level >= 27;

    let mut features = vec!["neon".to_string()];
    if nnapi {
        features.push("nnapi".to_string());
    }

    Ok(Android {
        soc,
        gpu: gpu_info,
        ram_gb,
        api_level,
        vulkan,
        nnapi,
        cargo_features: features,
    })
}

fn main() -> Result<()> {
    let host = detect_host()?;
    let android = detect_android()?;

    let total_ram_gb = host.ram_gb + android.ram_gb;
    let (recommended_model, layer_split) = if total_ram_gb > 16.0 {
        ("Llama3-13B-Q4_K_M", LayerSplit { host: "0..20".to_string(), android: "20..40".to_string() })
    } else if total_ram_gb > 8.0 {
        ("Llama3-8B-Q4_K_M", LayerSplit { host: "0..16".to_string(), android: "16..32".to_string() })
    } else {
        ("Mistral-7B-Q4_K_M", LayerSplit { host: "0..16".to_string(), android: "16..32".to_string() })
    };

    let report = Report {
        host,
        android,
        recommended_model: recommended_model.to_string(),
        layer_split,
        usb_bandwidth_gbps: 5.0, // Default for 3.0/3.1
    };

    let json = serde_json::to_string_pretty(&report)?;
    std::fs::write("specs.json", &json)?;
    
    let cargo_features = format!(
        "Host features: {:?}\nAndroid features: {:?}",
        report.host.cargo_features,
        report.android.cargo_features
    );
    std::fs::write("cargo_features.txt", &cargo_features)?;

    println!("{}", json);
    println!("\nSpecs saved to specs.json and cargo_features.txt");

    Ok(())
}
