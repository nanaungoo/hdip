use eframe::egui;
use tokio::runtime::Runtime;
use std::sync::{Arc, Mutex};
use transport::Transport;
use tokio::net::TcpStream;
use candle_core::{DType, Device, Tensor};

struct HdipApp {
    worker_addr: String,
    status: String,
    runtime: Arc<Runtime>,
    is_connected: bool,
    last_response_shape: Option<Vec<usize>>,
}

impl HdipApp {
    fn new(_cc: &eframe::CreationContext<'_>) -> Self {
        Self {
            worker_addr: "127.0.0.1:31337".to_owned(),
            status: "Disconnected".to_owned(),
            runtime: Arc::new(Runtime::new().unwrap()),
            is_connected: false,
            last_response_shape: None,
        }
    }
}

impl eframe::App for HdipApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        egui::CentralPanel::default().show(ctx, |ui| {
            ui.heading("HDIP GUI Orchestrator");

            ui.horizontal(|ui| {
                ui.label("Worker Address: ");
                ui.text_edit_singleline(&mut self.worker_addr);
            });

            if ui.button("Connect & Test").clicked() {
                self.status = "Connecting...".to_owned();
                let addr = self.worker_addr.clone();
                let ctx_clone = ctx.clone();
                // We'll use a channel or a shared state to update the status
                // For simplicity in this initial version, we'll just spawn and update a status string later
                // In a real app, we'd use something like a background thread or tokio task with a message queue
                
                let runtime = self.runtime.clone();
                std::thread::spawn(move || {
                    runtime.block_on(async move {
                        match TcpStream::connect(addr).await {
                            Ok(stream) => {
                                let mut transport = Transport::new(stream).await;
                                let device = Device::Cpu;
                                let dummy_input = Tensor::zeros((1, 10, 512), DType::F32, &device).unwrap();
                                
                                if let Err(e) = transport.send_tensor(&dummy_input).await {
                                     println!("Send error: {}", e);
                                } else {
                                     match transport.receive_tensor(&device).await {
                                         Ok(res) => {
                                             println!("Received: {:?}", res.shape());
                                             // Ideally update app state here safely
                                         }
                                         Err(e) => println!("Receive error: {}", e),
                                     }
                                }
                            }
                            Err(e) => println!("Connect error: {}", e),
                        }
                        ctx_clone.request_repaint();
                    });
                });
            }

            ui.label(format!("Status: {}", self.status));
            if let Some(shape) = &self.last_response_shape {
                ui.label(format!("Last Result Shape: {:?}", shape));
            }
        });
    }
}

fn main() -> eframe::Result<()> {
    let native_options = eframe::NativeOptions::default();
    eframe::run_native(
        "HDIP GUI",
        native_options,
        Box::new(|cc| Box::new(HdipApp::new(cc))),
    )
}
