// src/handlers/reports.rs
use axum::{extract::State, response::IntoResponse};
use printpdf::*;
use std::sync::Arc;
use crate::state::AppState;

pub async fn generate_pdf(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let (doc, page1, layer1) = PdfDocument::new("NeuroFlow Report", Mm(210.0), Mm(297.0), "Layer 1");
    let mut current_layer = doc.get_page(page1).get_layer(layer1);

    let text = "NeuroFlow AI Report\n\nМодель: Phi-3-mini\nВерсия: v";
    current_layer.add_text(text, 24, Mm(20.0), Mm(270.0));

    let version = state.model_version.load(std::sync::atomic::Ordering::Relaxed);
    current_layer.add_text(&version.to_string(), 36, Mm(100.0), Mm(250.0));

    let mut buffer = std::io::Cursor::new(Vec::new());
    doc.save(&mut buffer).unwrap();

    (
        [(
            axum::http::header::CONTENT_TYPE,
            "application/pdf".to_string(),
        )],
        buffer.into_inner(),
    )
        .into_response()
}