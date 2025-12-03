// src/ml/online_learner.rs
use linfa::dataset::{Dataset, Records};
use linfa_logistic::LogisticRegression;
use ndarray::Array2;

pub struct OnlineLearner {
    model: Option<LogisticRegression<f64>>,
}

impl OnlineLearner {
    pub fn new() -> Self {
        Self { model: None }
    }

    pub fn partial_fit(&mut self, x: &[f64], y: f64) {
        let features = Array2::from_shape_vec((1, x.len()), x.to_vec()).unwrap();
        let targets = Array2::from_shape_vec((1, 1), vec![y]).unwrap();
        let dataset = Dataset::new(features, targets);

        self.model = Some(
            self.model
                .take()
                .map(|m| m.partial_fit(&dataset).unwrap())
                .unwrap_or_else(|| LogisticRegression::default().fit(&dataset).unwrap())
        );
    }

    pub fn predict(&self, x: &[f64]) -> f64 {
        if let Some(model) = &self.model {
            let input = Array2::from_shape_vec((1, x.len()), x.to_vec()).unwrap();
            model.predict(&input)[0]
        } else {
            0.5
        }
    }
}