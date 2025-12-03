// src/llm.rs
use axum::{
    extract::{State, Form},
    response::sse::{Event, KeepAlive, Sse},
};
use candle_core::{Device, Tensor};
use candle_transformers::generation::{LogitsProcessor, SamplingMethod};
use candle_transformers::models::quantized_llm::{QMatMul, QuantizedLlm};
use candle_transformers::quantized::gguf_file;
use futures::stream::{self, StreamExt};
use serde::Deserialize;
use std::convert::Infallible;
use std::sync::Arc;
use tokio::sync::Mutex;

#[derive(Deserialize)]
pub struct ChatRequest {
    prompt: String,
}

pub struct LocalLLM {
    model: QuantizedLlm,
    device: Device,
    tokenizer: candle_transformers::quantized::tokenizer::Tokenizer,
    // Защита от параллельных запросов к одной модели
    lock: Mutex<()>,
}

impl LocalLLM {
    pub async fn new(model_path: &str) -> candle_core::Result<Self> {
        let device = Device::cuda_if_available(0).unwrap_or(Device::Cpu);
        println!("Загрузка модели на {:?}", device);

        let mut file = std::fs::File::open(model_path)?;
        let model = gguf_file::Content::read(&mut file)?;
        let model = QuantizedLlm::from_gguf(model, &device)?;

        let tokenizer = candle_transformers::quantized::tokenizer::Tokenizer::from_gguf(&mut file)?;

        Ok(Self {
            model,
            device,
            tokenizer,
            lock: Mutex::new(()),
        })
    }

    pub async fn generate_stream(
        &self,
        prompt: &str,
    ) -> impl futures::Stream<Item = String> + Send + 'static {
        let _guard = self.lock.lock().await; // сериализуем доступ к модели

        let mut tokens = self
            .tokenizer
            .encode(prompt, true)
            .map_err(|e| candle_core::Error::Msg(e.to_string()))
            .unwrap()
            .get_ids()
            .to_vec();

        let mut logits_processor = LogitsProcessor::new(42, Some(0.9), Some(1.0));
        let mut generated = 0;
        let max_tokens = 512;

        let model = self.model.clone();
        let device = self.device.clone();
        let tokenizer = self.tokenizer.clone();

        stream::unfold(
            (tokens, generated, logits_processor),
            move |(mut tokens, mut generated, mut logits_processor)| async move {
                if generated >= max_tokens {
                    return None;
                }

                let input = Tensor::new(tokens.as_slice(), &device).unwrap().unsqueeze(0).unwrap();
                let logits = model.forward(&input).unwrap();
                let logits = logits.squeeze(0).unwrap();
                let logits = logits.get(logits.dims()[1] - 1).unwrap();

                let next_token = logits_processor.sample(&logits).unwrap();
                tokens.push(next_token);

                let decoded = tokenizer
                    .decode(&[next_token])
                    .unwrap_or_else(|_| "[decode error]".to_string());

                generated += 1;

                Some((decoded, (tokens, generated, logits_processor)))
            },
        )
    }
}

// === Хендлер для HTMX ===
pub async fn chat_stream_handler(
    State(state): State<Arc<crate::state::AppState>>,
    Form(req): Form<ChatRequest>,
) -> Sse<impl futures::Stream<Item = Result<Event, Infallible>>> {
    let prompt = format!("<|user|>\n{}<|end|>\n<|assistant|>\n", req.prompt.trim());

    let stream = state.llm.generate_stream(&prompt).await;

    let sse_stream = stream.map(|token| {
        Ok(Event::default()
            .data(token)
            .event("message")) // HTMX будет ловить через hx-trigger="sse:message"
    });

    Sse::new(sse_stream).keep_alive(
        KeepAlive::new()
            .interval(std::time::Duration::from_secs(15))
            .text("heartbeat"),
    )
}