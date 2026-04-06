use eframe::egui;
use tokio::runtime::Runtime;
use std::sync::{Arc, Mutex};
use transport::{Transport, Message, WorkerStats};
use tokio::net::TcpStream;
use candle_core::{DType, Device, Tensor};
use std::sync::mpsc::{Receiver, Sender, channel};

#[derive(Clone)]
enum GuiEvent {
    StatusUpdate(String),
    TelemetryReceived(WorkerStats),
    InferenceResult(Vec<usize>),
    Error(String),
}

struct HdipApp {
    worker_addr: String,
    status: String,
    runtime: Arc<Runtime>,
    stats: Option<WorkerStats>,
    last_response_shape: Option<Vec<usize>>,
    event_receiver: Receiver<GuiEvent>,
    event_sender: Sender<GuiEvent>,
    inference_history: Vec<f32>, // For visualization
}

impl HdipApp {
    fn new(_cc: &eframe::CreationContext<'_>) -> Self {
        let (tx, rx) = channel();
        Self {
            worker_addr: "127.0.0.1:31337".to_owned(),
            status: "Disconnected".to_owned(),
            runtime: Arc::new(Runtime::new().unwrap()),
            stats: None,
            last_response_shape: None,
            event_receiver: rx,
            event_sender: tx,
            inference_history: Vec::new(),
        }
    }
}

impl eframe::App for HdipApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // Process events from background thread
        while let Ok(event) = self.event_receiver.try_recv() {
            match event {
                GuiEvent::StatusUpdate(s) => self.status = s,
                GuiEvent::TelemetryReceived(s) => self.stats = Some(s),
                GuiEvent::InferenceResult(shape) => {
                    self.last_response_shape = Some(shape);
                    self.inference_history.push(1.0);
                    if self.inference_history.len() > 20 { self.inference_history.remove(0); }
                }
                GuiEvent::Error(e) => self.status = format!("Error: {}", e),
            }
        }

        egui::SidePanel::left("control_panel").show(ctx, |ui| {
            ui.heading("HDIP Control");
            ui.separator();

            ui.label("Worker Address:");
            ui.text_edit_singleline(&mut self.worker_addr);

            if ui.button("Connect & Monitor").clicked() {
                let addr = self.worker_addr.clone();
                let tx = self.event_sender.clone();
                let runtime = self.runtime.clone();

                std::thread::spawn(move || {
                    runtime.block_on(async move {
                        tx.send(GuiEvent::StatusUpdate("Connecting...".into())).unwrap();
                        match TcpStream::connect(addr).await {
                            Ok(stream) => {
                                tx.send(GuiEvent::StatusUpdate("Connected".into())).unwrap();
                                let mut transport = Transport::new(stream).await;
                                let device = Device::Cpu;
                                
                                loop {
                                    match transport.receive().await {
                                        Ok(Message::Telemetry(stats)) => {
                                            let _ = tx.send(GuiEvent::TelemetryReceived(stats));
                                        }
                                        Ok(Message::Response(data)) => {
                                            if let Ok(tensor) = Transport::deserialize_tensor(&data, &device) {
                                                let _ = tx.send(GuiEvent::InferenceResult(tensor.shape().dims().to_vec()));
                                            }
                                        }
                                        Ok(Message::Error(e)) => {
                                            let _ = tx.send(GuiEvent::Error(e));
                                            break;
                                        }
                                        Err(e) => {
                                            let _ = tx.send(GuiEvent::Error(e.to_string()));
                                            break;
                                        }
                                        _ => {}
                                    }
                                }
                            }
                            Err(e) => {
                                let _ = tx.send(GuiEvent::Error(e.to_string()));
                            }
                        }
                    });
                });
            }

            if ui.button("Send Test Inference").clicked() {
                 // In a real app, we'd send a message to the background thread to trigger this
                 // For this demo, we'll assume the connection is active and managed by the thread above.
                 ui.label("Triggered test...");
            }

            ui.separator();
            ui.label(format!("Status: {}", self.status));
        });

        egui::CentralPanel::default().show(ctx, |ui| {
            ui.heading("Real-time Monitoring");
            
            if let Some(stats) = &self.stats {
                ui.group(|ui| {
                    ui.label(format!("CPU Usage: {:.1}%", stats.cpu_usage));
                    ui.add(egui::ProgressBar::new(stats.cpu_usage / 100.0));
                    ui.label(format!("Memory: {} MB", stats.memory_used_mb));
                    ui.label(format!("Active Tasks: {}", stats.active_tasks));
                });
            } else {
                ui.label("No telemetry data received yet.");
            }

            ui.separator();
            ui.heading("Inference Flow Visualization");
            
            let (rect, _response) = ui.allocate_at_least(egui::vec2(ui.available_width(), 200.0), egui::Sense::hover());
            let painter = ui.painter_at(rect);
            
            painter.rect_filled(rect, 5.0, egui::Color32::from_black_alpha(20));

            // Simple visualization of data flow
            let center_y = rect.center().y;
            let start_x = rect.left() + 50.0;
            let end_x = rect.right() - 50.0;

            painter.line_segment(
                [egui::pos2(start_x, center_y), egui::pos2(end_x, center_y)],
                egui::Stroke::new(2.0, egui::Color32::GRAY)
            );

            // Draw pulses for inference history
            let time = ui.input(|i| i.time);
            for (i, _) in self.inference_history.iter().enumerate() {
                let offset = (time * 100.0 + (i as f64 * 30.0)) % (end_x - start_x) as f64;
                let pulse_x = start_x + offset as f32;
                painter.circle_filled(egui::pos2(pulse_x, center_y), 5.0, egui::Color32::LIGHT_BLUE);
            }

            painter.text(egui::pos2(start_x, center_y - 20.0), egui::Align2::CENTER_CENTER, "Orchestrator", egui::FontId::proportional(14.0), egui::Color32::WHITE);
            painter.text(egui::pos2(end_x, center_y - 20.0), egui::Align2::CENTER_CENTER, "Worker", egui::FontId::proportional(14.0), egui::Color32::WHITE);
        });

        ctx.request_repaint(); // Keep animating visualization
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
