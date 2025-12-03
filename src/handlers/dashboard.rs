// src/handlers/dashboard.rs
use askama::Template;
use axum::{extract::State, response::Html};
use std::sync::Arc;

use crate::state::AppState;

#[derive(Template)]
#[template(path = "dashboard.html")]
pub struct DashboardTemplate {
    pub model_version: u64,
}

pub async fn dashboard(State(state): State<Arc<AppState>>) -> Html<String> {
    let version = state.model_version.load(std::sync::atomic::Ordering::Relaxed);
    let template = DashboardTemplate { model_version: version };
    Html(template.render().unwrap())
}

pub async fn accuracy_chart(State(state): State<Arc<AppState>>) -> Html<String> {
    let metrics = state.metrics.lock().await;
    let svg = generate_accuracy_svg(&metrics);
    Html(svg)
}

fn generate_accuracy_svg(metrics: &[f64]) -> String {
    if metrics.is_empty() {
        return "<div class='text-gray-500'>Нет данных</div>".to_string();
    }
    let max_y = metrics.iter().copied().fold(0.0_f64, f64::max).max(1.0);
    let width = 600;
    let height = 300;
    let points: String = metrics
        .iter()
        .enumerate()
        .map(|(i, &v)| format!("{},{}", i * 10, height - (v / max_y * height as f64) as i32))
        .collect::<Vec<_>>()
        .join(" ");

    format!(
        r#"<svg viewBox="0 0 {width} {height}" class="w-full h-64">
            <polyline fill="none" stroke="#6366f1" stroke-width="3" points="{points}" />
            <text x="10" y="20" class="text-sm fill-gray-600">Точность: {:.2}%</text>
        </svg>"#,
        metrics.last().unwrap() * 100.0
    )
}