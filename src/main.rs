// src/main.rs
use axum::{
    Router,
    extract::DefaultBodyLimit,
    middleware,
};
use tower::ServiceBuilder;
use tower_http::{
    cors::CorsLayer,
    limit::RateLimitLayer,
    trace::TraceLayer,
    services::ServeDir,
};
use std::time::Duration;
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt};

mod config;
mod state;
mod handlers;
mod ml;
mod middleware;

use config::AppConfig;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Structured JSON logs + OTLP
    let otlp = opentelemetry_otlp::new_pipeline()
        .tracing()
        .with_exporter(opentelemetry_otlp::new_exporter().tonic())
        .install_batch(opentelemetry_sdk::runtime::Tokio)?;

    tracing_subscriber::registry()
        .with(tracing_subscriber::EnvFilter::from_default_env())
        .with(tracing_subscriber::fmt::layer().json())
        .with(tracing_opentelemetry::layer().with_tracer(otlp.tracer("neuroflow")))
        .init();

    let config = AppConfig::load()?;
    let state = state::AppState::new(&config).await?;

    let app = Router::new()
        .route("/health", axum::routing::get(|| async { "OK" }))
        .route("/ready", axum::routing::get(|| async { "READY" }))
        .nest("/api", handlers::routes())
        .nest_service("/static", ServeDir::new("static"))
        .layer(
            ServiceBuilder::new()
                .layer(TraceLayer::new_for_http())
                .layer(CorsLayer::permissive())
                .layer(RateLimitLayer::new(config.rate_limit_per_minute, Duration::from_secs(60)))
                .layer(DefaultBodyLimit::max(config.max_upload_size))
                .layer(middleware::auth::require_api_key)
        )
        .with_state(state);

    let listener = tokio::net::TcpListener::bind(format!("{}:{}", config.host, config.port)).await?;
    tracing::info!("NeuroFlow запущен на {}:{}", config.host, config.port);

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;

    opentelemetry::global::shutdown_tracer_provider();
    Ok(())
}

async fn shutdown_signal() {
    tokio::signal::ctrl_c().await.expect("Не удалось установить Ctrl+C handler");
    tracing::info!("Получен сигнал завершения...");
}