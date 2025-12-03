// src/handlers/upload.rs
use axum::{
    extract::{State, Multipart},
    response::Html,
};
use std::sync::Arc;
use crate::state::AppState;

pub async fn upload_dataset_handler(
    State(state): State<Arc<AppState>>,
    mut multipart: Multipart,
) -> Result<Html<String>, (axum::http::StatusCode, String)> {
    while let Some(field) = multipart.next_field().await.unwrap() {
        if field.name() == Some("file") {
            let data = field.bytes().await.unwrap();
            // Здесь можно парсить CSV и обучать online_learner
            state.online_learner.lock().await.partial_fit_from_csv(&data);
        }
    }
    Ok(Html("<div class='text-green-600'>Датасет загружен и модель дообучена!</div>".to_string()))
}

pub async fn feedback_handler(
    State(state): State<Arc<AppState>>,
    axum::extract::Json(payload): axum::extract::Json<serde_json::Value>,
) -> Html<String> {
    let correct = payload["correct"].as_bool().unwrap_or(false);
    state.metrics.lock().await.push(if correct { 0.98 } else { 0.75 });
    state.model_version.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Html("<div class='text-blue-600'>Обратная связь учтена. Версия модели обновлена.</div>".to_string())
}