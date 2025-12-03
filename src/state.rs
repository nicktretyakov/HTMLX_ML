// src/state.rs
use std::sync::{Arc, atomic::AtomicU64};
use tokio::sync::Mutex;
use crate::ml::*;

pub struct AppState {
    pub classifier: Mutex<classifier::ImageClassifier>,
    pub regressor: Mutex<regressor::Regressor>,
    pub detector: Mutex<detector::ObjectDetector>,
    pub llm: Arc<llm::LocalLLM>,
    pub online_learner: Mutex<online_learner::OnlineLearner>,
    pub model_version: AtomicU64,
    pub metrics: Mutex<Vec<f64>>,
}

impl AppState {
    pub async fn new() -> Result<Self, Box<dyn std::error::Error>> {
        Ok(Self {
            classifier: Mutex::new(classifier::ImageClassifier::load().await?),
            regressor: Mutex::new(regressor::Regressor::load()?),
            detector: Mutex::new(detector::ObjectDetector::load()?),
            llm: Arc::new(llm::LocalLLM::new("models/phi-3-mini-4k-instruct-q4.gguf").await?),
            online_learner: Mutex::new(online_learner::OnlineLearner::new()),
            model_version: AtomicU64::new(1),
            metrics: Mutex::new(vec![0.92, 0.94, 0.96]),
        })
    }
}