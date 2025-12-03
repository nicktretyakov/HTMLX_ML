// src/ml/detector.rs
use tract_onnx::prelude::*;
use image::DynamicImage;

#[derive(Debug)]
pub struct Detection {
    pub label: String,
    pub confidence: f32,
    pub bbox: [f32; 4], // x1, y1, x2, y2
}

pub struct ObjectDetector {
    model: SimplePlan<TypedFact, Box<dyn TypedOp>, Graph<TypedFact, Box<dyn TypedOp>>>,
    labels: Vec<String>,
}

impl ObjectDetector {
    pub fn load() -> Result<Self, TractError> {
        let model = tract_onnx::onnx()
            .model_for_path("models/yolov8n.onnx")?
            .with_input_fact(0, InferenceFact::dt_shape(f32::datum_type(), tvec!(1, 3, 640, 640)))?
            .into_optimized()?
            .into_runnable()?;

        let labels = include_str!("../../models/coco.names")
            .lines()
            .map(|s| s.to_string())
            .collect();

        Ok(Self { model, labels })
    }

    pub fn detect(&self, img: &DynamicImage) -> Vec<Detection> {
        let resized = img.resize_exact(640, 640, image::imageops::FilterType::Lanczos3)
            .to_rgb8();
        let array = tract_ndarray::Array4::from_shape_fn((1, 3, 640, 640), |(_, c, y, x)| {
            let pixel = resized.get_pixel(x as u32, y as u32);
            pixel[c] as f32 / 255.0
        });

        let tensor = array.into_tensor();
        let result = self.model.run(tvec!(tensor.into())).unwrap();
        let output = result[0].to_array_view::<f32>().unwrap();

        // Упрощённый постпроцессинг YOLO
        let mut detections = vec![];
        for row in output.axis_iter(ndarray::Axis(2)) {
            let confidence = row[4];
            if confidence > 0.5 {
                let class_id = row[5..].iter().enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                    .map(|(i, _)| i)
                    .unwrap();
                detections.push(Detection {
                    label: self.labels[class_id].clone(),
                    confidence,
                    bbox: [row[0], row[1], row[2], row[3]],
                });
            }
        }
        detections
    }
}