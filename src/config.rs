// src/config.rs
use config::{Config, Environment, File};
use serde::Deserialize;

#[derive(Debug, Deserialize, Clone)]
pub struct AppConfig {
    pub host: String,
    pub port: u16,
    pub model_path: String,
    pub max_upload_size: u64,
    pub rate_limit_per_minute: u64,
}

impl AppConfig {
    pub fn load() -> Result<Self, config::ConfigError> {
        Config::builder()
            .add_source(File::with_name("config/default").required(false))
            .add_source(File::with_name("config/production").required(false))
            .add_source(Environment::with_prefix("NEUROFLOW"))
            .build()?
            .try_deserialize()
    }
}