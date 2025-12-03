// src/handlers/predict.rs
use axum::{
    extract::{State, Multipart, Form},
    response::{sse::{Event, Sse, KeepAlive}, IntoResponse},
};
use std::convert::Infallible;
use futures::StreamExt;
use async_stream::stream;
use serde::Deserialize;
use crate::{state::AppState, ml};

#[derive(Deserialize)]
pub struct RegressInput {
    area: f32,
    rooms: u32,
    year: u32,
}

pub async fn classify(
    State(state): State<Arc<AppState>>,
    mut multipart: Multipart,
) -> Result<Html<String>, (axum::http::StatusCode, String)> {
    let image = extract_image(multipart).await?;
    let (label, prob) = state.classifier.lock().await.predict(&image);
    Ok(Html(format!(
        "<div class='text-xl font-bold text-indigo-600'>{} ({:.1}%)</div>",
        label, prob * 100.0
    )))
}

pub async fn detect(
    State(state): State<Arc<AppState>>,
    mut multipart: Multipart,
) -> Result<Html<String>, (axum::http::StatusCode, String)> {
    let image = extract_image(multipart).await?;
    let detections = state.detector.lock().await.detect(&image);
    let html = detections.iter().map(|d| {
        format!("<div class='badge badge-primary'>{}</div>", d.label)
    }).collect::<String>();
    Ok(Html(html))
}

pub async fn regress(
    State(state): State<Arc<AppState>>,
    Form(input): Form<RegressInput>,
) -> Html<String> {
    let price = state.regressor.lock().await.predict(&[input.area, input.rooms as f32, input.year as f32]);
    Html(format!("<div class='text-3xl font-bold text-green-600'>${:.0}K</div>", price / 1000.0))
}

pub async fn chat_stream(
    State(state): State<Arc<AppState>>,
    Form(payload): Form<serde_json::Value>,
) -> impl IntoResponse {
    let prompt = payload["prompt"].as_str().unwrap_or("").to_string();
    let stream = state.llm.generate_stream(&prompt).await;

    let sse_stream = stream.map(|token| {
        Ok::<_, Infallible>(Event::default().data(token).event("token"))
    });

    Sse::new(sse_stream).keep_alive(
        KeepAlive::new()
            .interval(std::time::Duration::from_secs(15))
            .text("keep-alive")
    )
}

async fn extract_image(mut multipart: Multipart) -> Result<Vec<u8>, (axum::http::StatusCode, String)> {
    while let Some(field) = multipart.next_field().await.unwrap() {
        if field.name() == Some("image") {
            return Ok(field.bytes().await.unwrap().to_vec());
        }
    }
    Err((axum::http::StatusCode::BAD_REQUEST, "No image".into()))
}