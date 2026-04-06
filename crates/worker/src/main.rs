use anyhow::Result;
use candle_core::Device;
use clap::Parser;
use std::net::SocketAddr;
use std::ops::Range;
use tokio::net::TcpListener;
use transport::{Transport, Message, WorkerStats};
use sysinfo::System;

#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
struct Args {
    #[arg(long, default_value = "0.0.0.0:31337")]
    listen_addr: SocketAddr,
    #[arg(long, default_value = "20..40")]
    layers: String,
}

fn parse_range(s: &str) -> Result<Range<usize>> {
    let parts: Vec<&str> = s.split("..").collect();
    let start = parts[0].parse::<usize>()?;
    let end = parts[1].parse::<usize>()?;
    Ok(start..end)
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    let _layer_range = parse_range(&args.layers)?;

    println!("Worker listening on {}...", args.listen_addr);
    let listener = TcpListener::bind(args.listen_addr).await?;
    let (stream, peer) = listener.accept().await?;
    println!("Accepted connection from {}", peer);
    
    let mut transport = Transport::new(stream).await;
    let device = Device::Cpu;
    let mut sys = System::new_all();
    let mut interval = tokio::time::interval(std::time::Duration::from_secs(2));

    loop {
        tokio::select! {
            _ = interval.tick() => {
                sys.refresh_all();
                let stats = WorkerStats {
                    cpu_usage: sys.global_cpu_usage(),
                    memory_used_mb: sys.used_memory() / 1024 / 1024,
                    active_tasks: 1, // Simple placeholder
                };
                if let Err(e) = transport.send_telemetry(&stats).await {
                    println!("Failed to send telemetry: {}", e);
                    break;
                }
            }
            msg = transport.receive() => {
                match msg {
                    Ok(Message::Forward(data)) => {
                        let tensor = Transport::deserialize_tensor(&data, &device)?;
                        println!("Received tensor of shape {:?}", tensor.shape());
                        let output = (tensor + 1.0)?;
                        transport.send_response(&output).await?;
                    }
                    Ok(_) => {}
                    Err(e) => {
                        println!("Connection closed or error: {}", e);
                        break;
                    }
                }
            }
        }
    }
    Ok(())
}
