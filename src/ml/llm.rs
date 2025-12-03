// src/ml/llm.rs
use candle_core::{Device, Tensor, Result};
use candle_transformers::generation::LogitsProcessor;
use candle_transformers::quantized::gguf_file;
use candle_transformers::quantized::llama::ModelWeights;
use futures::stream::{Stream, StreamExt};
use async_stream::stream;

pub struct LocalLLM {
    model: ModelWeights,
    device: Device,
    tokenizer: candle_transformers::quantized::tokenizer::Tokenizer,
}

impl LocalLLM {
    pub async fn new(path: &str) -> Result<Self> {
        let device = Device::cuda_if_available(0).unwrap_or(Device::Cpu);
        let mut file = std::fs::File::open(path)?;
        let content = gguf_file::Content::read(&mut file)?;
        let model = ModelWeights::from_gguf(content, &device)?;
        let tokenizer = candle_transformers::quantized::tokenizer::Tokenizer::from_gguf(&mut file)?;
        Ok(Self { model, device, tokenizer })
    }

    pub async fn generate_stream(&self, prompt: &str) -> impl Stream<Item = String> {
        let mut tokens = self.tokenizer.encode(prompt, true).unwrap().get_ids().to_vec();
        let mut processor = LogitsProcessor::new(42, Some(0.8), Some(1.0));

        stream! {
            for _ in 0..512 {
                let input = Tensor::new(tokens.as_slice(), &self.device)?.unsqueeze(0)?;
                let logits = self.model.forward(&input, tokens.len() - 1)?;
                let next_token = processor.sample(&logits.squeeze(0)?)?;
                tokens.push(next_token);

                if next_token == self.tokenizer.get_eos_token().unwrap_or(2) {
                    break;
                }

                if let Ok(text) = self.tokenizer.decode(&[next_token]) {
                    yield text;
                }
            }
        }
    }
}