use anyhow::{anyhow, Result};
use candle_core::{DType, Device, Tensor};
use futures::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};
use tokio::net::TcpStream;
use tokio_util::codec::{Framed, LengthDelimitedCodec};

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct WorkerStats {
    pub cpu_usage: f32,
    pub memory_used_mb: u64,
    pub active_tasks: u32,
}

#[derive(Serialize, Deserialize, Debug)]
pub enum Message {
    Forward(Vec<u8>), // Safetensors-serialized tensor data
    Response(Vec<u8>),
    Telemetry(WorkerStats),
    Error(String),
}

pub struct Transport {
    framed: Framed<TcpStream, LengthDelimitedCodec>,
}

impl Transport {
    pub async fn new(stream: TcpStream) -> Self {
        let framed = Framed::new(stream, LengthDelimitedCodec::new());
        Self { framed }
    }

    pub fn serialize_tensor(tensor: &Tensor) -> Result<Vec<u8>> {
        let dtype = match tensor.dtype() {
            DType::F32 => safetensors::Dtype::F32,
            _ => return Err(anyhow!("Only supports F32 for now")),
        };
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

    pub fn deserialize_tensor(data: &[u8], device: &Device) -> Result<Tensor> {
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

    pub async fn send_tensor(&mut self, tensor: &Tensor) -> Result<()> {
        let data = Self::serialize_tensor(tensor)?;
        let msg = Message::Forward(data);
        let config = bincode::config::standard();
        let bytes = bincode::serde::encode_to_vec(&msg, config)?;
        self.framed.send(bytes.into()).await?;
        Ok(())
    }

    pub async fn receive(&mut self) -> Result<Message> {
        let bytes = self.framed.next().await
            .ok_or_else(|| anyhow!("Connection closed"))??;
        
        let config = bincode::config::standard();
        let (msg, _): (Message, _) = bincode::serde::decode_from_slice(&bytes, config)?;
        Ok(msg)
    }

    pub async fn receive_tensor(&mut self, device: &Device) -> Result<Tensor> {
        match self.receive().await? {
            Message::Forward(data) | Message::Response(data) => {
                Self::deserialize_tensor(&data, device)
            }
            Message::Telemetry(_) => Err(anyhow!("Received telemetry instead of tensor")),
            Message::Error(e) => Err(anyhow!("Remote error: {}", e)),
        }
    }

    pub async fn send_telemetry(&mut self, stats: &WorkerStats) -> Result<()> {
        let msg = Message::Telemetry(stats.clone());
        let config = bincode::config::standard();
        let bytes = bincode::serde::encode_to_vec(&msg, config)?;
        self.framed.send(bytes.into()).await?;
        Ok(())
    }

    pub async fn send_response(&mut self, tensor: &Tensor) -> Result<()> {
        let data = Self::serialize_tensor(tensor)?;
        let msg = Message::Response(data);
        let config = bincode::config::standard();
        let bytes = bincode::serde::encode_to_vec(&msg, config)?;
        self.framed.send(bytes.into()).await?;
        Ok(())
    }
}
