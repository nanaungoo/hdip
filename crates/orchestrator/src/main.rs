use anyhow::{anyhow, Result};
use candle_core::{DType, Device, Tensor};
use clap::Parser;
use std::net::SocketAddr;
use std::ops::Range;
use tokio::net::TcpStream;
use transport::Transport;

#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
struct Args {
    #[arg(long, default_value = "127.0.0.1:31337")]
    worker_addr: SocketAddr,
    #[arg(long, default_value = "0..20")]
    layers: String,
}

fn parse_range(s: &str) -> Result<Range<usize>> {
    let parts: Vec<&str> = s.split("..").collect();
    if parts.len() != 2 {
        return Err(anyhow!("Invalid range format. Use 'start..end'"));
    }
    let start = parts[0].parse::<usize>()?;
    let end = parts[1].parse::<usize>()?;
    Ok(start..end)
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    let _layer_range = parse_range(&args.layers)?;

    println!("Orchestrator connecting to worker at {}...", args.worker_addr);
    let stream = TcpStream::connect(args.worker_addr).await?;
    let mut transport = Transport::new(stream).await;
    println!("Connected!");

    let device = Device::Cpu; 
    
    // Initial test: Send a dummy tensor
    let dummy_input = Tensor::zeros((1, 10, 512), DType::F32, &device)?;
    println!("Sending dummy tensor of shape {:?}", dummy_input.shape());
    
    transport.send_tensor(&dummy_input).await?;
    
    println!("Waiting for response...");
    let result = transport.receive_tensor(&device).await?;
    println!("Received response tensor of shape {:?}", result.shape());

    Ok(())
}
