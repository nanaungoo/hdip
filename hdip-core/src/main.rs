use anyhow::{anyhow, Result};
use candle_core::{DType, Device, Tensor};
use clap::{Parser, Subcommand};
use futures::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};
use std::net::SocketAddr;
use std::ops::Range;
use tokio::net::{TcpListener, TcpStream};
use tokio_util::codec::{Framed, LengthDelimitedCodec};

#[derive(Serialize, Deserialize, Debug, Clone)]
struct ShardConfig {
    layers: Range<usize>,
    is_host: bool,
}

#[derive(Serialize, Deserialize, Debug)]
enum Message {
    Forward(Vec<u8>), // Safetensors-serialized tensor data
    Response(Vec<u8>),
    Error(String),
}

struct Transport {
    framed: Framed<TcpStream, LengthDelimitedCodec>,
}

impl Transport {
    async fn new(stream: TcpStream) -> Self {
        let framed = Framed::new(stream, LengthDelimitedCodec::new());
        Self { framed }
    }

    fn serialize_tensor(tensor: &Tensor) -> Result<Vec<u8>> {
        let dtype = match tensor.dtype() {
            DType::F32 => safetensors::Dtype::F32,
            _ => return Err(anyhow!("Prototype only supports F32")),
        };
        // This is slow but safe for prototype
        let data = tensor.flatten_all()?.to_vec1::<f32>()?;
        let data_bytes: &[u8] = bytemuck::cast_slice(&data);
        
        let tensor_view = safetensors::tensor::TensorView::new(
            dtype,
            tensor.shape().dims().to_vec(),
            data_bytes,
        ).map_err(|e| anyhow!("Safetensors view error: {}", e))?;

        let mut tensors = std::collections::HashMap::new();
        tensors.insert("hidden_states", tensor_view);
        
        let bytes = safetensors::tensor::serialize(tensors, None)
            .map_err(|e| anyhow!("Safetensors serialize error: {}", e))?;
        Ok(bytes)
    }

    fn deserialize_tensor(data: &[u8], device: &Device) -> Result<Tensor> {
        let st = safetensors::SafeTensors::deserialize(data)
            .map_err(|e| anyhow!("Safetensors error: {}", e))?;
        let view = st.tensor("hidden_states")
            .map_err(|e| anyhow!("Tensor not found: {}", e))?;
        
        let dtype = match view.dtype() {
            safetensors::Dtype::F32 => DType::F32,
            safetensors::Dtype::F16 => DType::F16,
            safetensors::Dtype::BF16 => DType::BF16,
            _ => return Err(anyhow!("Unsupported dtype: {:?}", view.dtype())),
        };

        let tensor = Tensor::from_raw_buffer(
            view.data(),
            dtype,
            &view.shape().to_vec(),
            device
        )?;
        Ok(tensor)
    }

    async fn send_tensor(&mut self, tensor: &Tensor) -> Result<()> {
        let data = Self::serialize_tensor(tensor)?;
        let msg = Message::Forward(data);
        let config = bincode::config::standard();
        let bytes = bincode::serde::encode_to_vec(&msg, config)?;
        self.framed.send(bytes.into()).await?;
        Ok(())
    }

    async fn receive_tensor(&mut self, device: &Device) -> Result<Tensor> {
        let bytes = self.framed.next().await
            .ok_or_else(|| anyhow!("Connection closed"))??;
        
        let config = bincode::config::standard();
        let (msg, _): (Message, _) = bincode::serde::decode_from_slice(&bytes, config)?;
        match msg {
            Message::Forward(data) | Message::Response(data) => {
                Self::deserialize_tensor(&data, device)
            }
            Message::Error(e) => Err(anyhow!("Remote error: {}", e)),
        }
    }

    async fn send_response(&mut self, tensor: &Tensor) -> Result<()> {
        let data = Self::serialize_tensor(tensor)?;
        let msg = Message::Response(data);
        let config = bincode::config::standard();
        let bytes = bincode::serde::encode_to_vec(&msg, config)?;
        self.framed.send(bytes.into()).await?;
        Ok(())
    }
}

#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
struct Args {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    Orchestrator {
        #[arg(long, default_value = "127.0.0.1:31337")]
        worker_addr: SocketAddr,
        #[arg(long, default_value = "0..20")]
        layers: String,
    },
    Worker {
        #[arg(long, default_value = "0.0.0.0:31337")]
        listen_addr: SocketAddr,
        #[arg(long, default_value = "20..40")]
        layers: String,
    },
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

async fn run_orchestrator(addr: SocketAddr, _layers: Range<usize>) -> Result<()> {
    println!("Orchestrator connecting to worker at {}...", addr);
    let stream = TcpStream::connect(addr).await?;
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

async fn run_worker(addr: SocketAddr, _layers: Range<usize>) -> Result<()> {
    println!("Worker listening on {}...", addr);
    let listener = TcpListener::bind(addr).await?;
    let (stream, peer) = listener.accept().await?;
    println!("Accepted connection from {}", peer);
    
    let mut transport = Transport::new(stream).await;
    let device = Device::Cpu;

    loop {
        match transport.receive_tensor(&device).await {
            Ok(tensor) => {
                println!("Received tensor of shape {:?}", tensor.shape());
                // Simulate some work: increment elements
                let output = (tensor + 1.0)?;
                println!("Sending response...");
                transport.send_response(&output).await?;
            }
            Err(e) => {
                println!("Connection closed or error: {}", e);
                break;
            }
        }
    }
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();

    match args.command {
        Commands::Orchestrator { worker_addr, layers } => {
            let layer_range = parse_range(&layers)?;
            run_orchestrator(worker_addr, layer_range).await?;
        }
        Commands::Worker { listen_addr, layers } => {
            let layer_range = parse_range(&layers)?;
            run_worker(listen_addr, layer_range).await?;
        }
    }

    Ok(())
}
