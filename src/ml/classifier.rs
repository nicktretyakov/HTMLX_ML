// src/ml/classifier.rs
use burn::{
    config::Config,
    module::Module,
    nn::{conv::Conv2d, BatchNorm, Linear, Relu},
    tensor::{backend::AutodiffBackend, Tensor, Device},
    record::BinBytesRecorder,
};
use image::DynamicImage;
use std::path::Path;

#[derive(Config)]
pub struct ResNetConfig {
    num_classes: usize,
}

#[derive(Module, Debug)]
pub struct ResNet<B: AutodiffBackend> {
    conv1: Conv2d<B>,
    bn1: BatchNorm<B, 2>,
    layer1: BasicBlock<B>,
    // ... упрощённо, в реальном проекте — полный ResNet50
    fc: Linear<B>,
    relu: Relu,
}

#[derive(Module, Debug)]
pub struct BasicBlock<B: AutodiffBackend> {
    conv1: Conv2d<B>,
    bn1: BatchNorm<B, 2>,
    conv2: Conv2d<B>,
    bn2: BatchNorm<B, 2>,
    relu: Relu,
}

pub struct ImageClassifier {
    model: ResNet<burn::tensor::backend::NdArrayBackend>,
    device: Device,
    labels: Vec<String>,
}

impl ImageClassifier {
    pub async fn load() -> Result<Self, Box<dyn std::error::Error>> {
        let device = Device::Cpu;
        let config = ResNetConfig::new(1000);
        let model = config.init(&device);

        // Загрузка весов (в реальном проекте — из .pt или .bin)
        // let record = BinBytesRecorder::default().load("models/resnet50.bin".into(), &device)?;
        // let model = model.load_record(record);

        let labels = include_str!("../../models/imagenet_labels.txt")
            .lines()
            .map(|s| s.to_string())
            .collect();

        Ok(Self { model, device, labels })
    }

    pub fn predict(&self, img: &DynamicImage) -> (String, f32) {
        let input = preprocess_image(img);
        let output = self.model.forward(input);
        let probs = burn::tensor::activation::softmax(output, 1);
        let (prob, idx) = probs.into_scalar().max_dim(0);
        (self.labels[idx as usize].clone(), prob)
    }
}

fn preprocess_image(img: &DynamicImage) -> Tensor<burn::tensor::backend::NdArrayBackend, 4> {
    let img = img.resize_exact(224, 224, image::imageops::FilterType::Lanczos3)
        .to_rgb8();
    let mut data = vec![];
    for pixel in img.pixels() {
        data.push(pixel[0] as f32 / 255.0);
        data.push(pixel[1] as f32 / 255.0);
        data.push(pixel[2] as f32 / 255.0);
    }
    Tensor::from_data(data.as_slice(), [1, 3, 224, 224].into())
}