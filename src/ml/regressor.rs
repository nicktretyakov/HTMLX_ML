// src/ml/regressor.rs
use tract_onnx::prelude::*;
use std::path::Path;

pub struct Regressor {
    model: SimplePlan<TypedFact, Box<dyn TypedOp>, Graph<TypedFact, Box<dyn TypedOp>>>,
}

impl Regressor {
    pub fn load() -> Result<Self, TractError> {
        let model = tract_onnx::onnx()
            .model_for_path("models/house_prices.onnx")?
            .with_input_fact(0, f32::fact([1, 3]).into())?
            .into_optimized()?
            .into_runnable()?;

        Ok(Self { model })
    }

    pub fn predict(&self, features: &[f32]) -> f32 {
        let input = tract_ndarray::Array2::from_shape_vec((1, features.len()), features.to_vec()).unwrap();
        let tensor = input.into_tensor();
        let result = self.model.run(tvec!(tensor.into())).unwrap();
        result[0].to_scalar::<f32>().unwrap().clone()
    }
}