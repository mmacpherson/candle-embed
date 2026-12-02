//! Pure-Rust BERT sentence embedding inference backed by Candle, exposed to Python via PyO3.

use std::path::Path;

use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::bert::{BertModel, Config as BertConfig};
use numpy::{IntoPyArray, PyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use tokenizers::{PaddingParams, PaddingStrategy, PostProcessor, Tokenizer, TruncationParams};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pooling {
    Cls,
    Mean,
}

impl Pooling {
    fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "cls" => Ok(Self::Cls),
            "mean" => Ok(Self::Mean),
            other => Err(format!(
                "unsupported pooling {other:?}; expected 'cls' or 'mean'"
            )),
        }
    }
}

/// Core pure-Rust BERT embedder (no Python dependency in its methods).
pub struct BertEmbedder {
    model: BertModel,
    tokenizer: Tokenizer,
    device: Device,
    hidden_size: usize,
    pooling: Pooling,
    normalize: bool,
}

impl BertEmbedder {
    pub fn from_files(
        config_path: &Path,
        tokenizer_path: &Path,
        weights_path: &Path,
        pooling: Pooling,
        max_length: Option<usize>,
        normalize: bool,
    ) -> Result<Self, String> {
        let config_str = std::fs::read_to_string(config_path)
            .map_err(|e| format!("failed to read config {}: {e}", config_path.display()))?;
        let config: BertConfig = serde_json::from_str(&config_str)
            .map_err(|e| format!("failed to parse BERT config: {e}"))?;
        let hidden_size = config.hidden_size;
        let max_len = max_length
            .unwrap_or(config.max_position_embeddings)
            .min(config.max_position_embeddings);
        if max_len == 0 {
            return Err("max_length must be >= 1".to_string());
        }

        let mut tokenizer = Tokenizer::from_file(tokenizer_path)
            .map_err(|e| format!("failed to load tokenizer {}: {e}", tokenizer_path.display()))?;
        let special_tokens = tokenizer
            .get_post_processor()
            .map_or(0, |p| p.added_tokens(false));
        let min_len = special_tokens + 1;
        if max_len < min_len {
            return Err(format!(
                "max_length ({max_len}) must be >= {min_len} to fit {special_tokens} special tokens and at least 1 content token"
            ));
        }
        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length: max_len,
                ..Default::default()
            }))
            .map_err(|e| format!("failed to configure truncation: {e}"))?;
        tokenizer.with_padding(Some(PaddingParams {
            strategy: PaddingStrategy::BatchLongest,
            pad_id: config.pad_token_id as u32,
            ..Default::default()
        }));

        let weights_bytes = std::fs::read(weights_path)
            .map_err(|e| format!("failed to read weights {}: {e}", weights_path.display()))?;
        let device = Device::Cpu;
        let vb = VarBuilder::from_buffered_safetensors(weights_bytes, DType::F32, &device)
            .map_err(|e| format!("failed to load safetensors: {e}"))?;
        let vb = if vb.contains_tensor("bert.embeddings.word_embeddings.weight") {
            vb.pp("bert")
        } else {
            vb
        };
        let model = BertModel::load(vb, &config)
            .map_err(|e| format!("failed to construct BertModel: {e}"))?;

        Ok(Self {
            model,
            tokenizer,
            device,
            hidden_size,
            pooling,
            normalize,
        })
    }

    pub fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    /// Encode a batch of texts into a flat row-major `Vec<f32>` of shape `(texts.len(), hidden_size)`.
    pub fn embed_batch(&self, texts: &[String]) -> Result<Vec<f32>, String> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }

        let inputs: Vec<&str> = texts.iter().map(String::as_str).collect();
        let encodings = self
            .tokenizer
            .encode_batch(inputs, true)
            .map_err(|e| format!("tokenization failed: {e}"))?;

        let batch_size = encodings.len();
        let seq_len = encodings[0].len();

        let mut input_ids_flat = Vec::with_capacity(batch_size * seq_len);
        let mut token_type_ids_flat = Vec::with_capacity(batch_size * seq_len);
        let mut attention_mask_flat = Vec::with_capacity(batch_size * seq_len);

        for enc in &encodings {
            input_ids_flat.extend_from_slice(enc.get_ids());
            token_type_ids_flat.extend_from_slice(enc.get_type_ids());
            attention_mask_flat.extend_from_slice(enc.get_attention_mask());
        }

        let input_ids = Tensor::from_vec(input_ids_flat, (batch_size, seq_len), &self.device)
            .map_err(|e| format!("input_ids tensor error: {e}"))?;
        let token_type_ids =
            Tensor::from_vec(token_type_ids_flat, (batch_size, seq_len), &self.device)
                .map_err(|e| format!("token_type_ids tensor error: {e}"))?;
        let attention_mask =
            Tensor::from_vec(attention_mask_flat, (batch_size, seq_len), &self.device)
                .map_err(|e| format!("attention_mask tensor error: {e}"))?;

        let hidden = self
            .model
            .forward(&input_ids, &token_type_ids, Some(&attention_mask))
            .map_err(|e| format!("forward pass failed: {e}"))?;

        let pooled = match self.pooling {
            Pooling::Cls => hidden
                .i((.., 0, ..))
                .map_err(|e| format!("CLS pooling failed: {e}"))?,
            Pooling::Mean => {
                let mask_f = attention_mask
                    .to_dtype(DType::F32)
                    .and_then(|m| m.unsqueeze(2))
                    .map_err(|e| format!("mask broadcast failed: {e}"))?;
                let masked = hidden
                    .broadcast_mul(&mask_f)
                    .map_err(|e| format!("masked multiply failed: {e}"))?;
                let summed = masked
                    .sum(1)
                    .map_err(|e| format!("masked sum failed: {e}"))?;
                let counts = mask_f
                    .sum(1)
                    .and_then(|c| c.clamp(1e-9_f64, f64::INFINITY))
                    .map_err(|e| format!("mask count failed: {e}"))?;
                summed
                    .broadcast_div(&counts)
                    .map_err(|e| format!("mean division failed: {e}"))?
            }
        };

        let out = if self.normalize {
            let norms = pooled
                .sqr()
                .and_then(|s| s.sum_keepdim(1))
                .and_then(|s| s.sqrt())
                .and_then(|s| s.clamp(1e-12_f64, f64::INFINITY))
                .map_err(|e| format!("L2 norm failed: {e}"))?;
            pooled
                .broadcast_div(&norms)
                .map_err(|e| format!("L2 normalization failed: {e}"))?
        } else {
            pooled
        };

        let out = out
            .contiguous()
            .map_err(|e| format!("contiguous failed: {e}"))?;
        out.flatten_all()
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| format!("tensor extraction failed: {e}"))
    }
}

#[pyclass(name = "_BertEmbedder")]
struct PyBertEmbedder {
    inner: BertEmbedder,
}

#[pymethods]
impl PyBertEmbedder {
    #[new]
    #[pyo3(signature = (config_path, tokenizer_path, weights_path, pooling="mean", max_length=None, normalize=true))]
    fn new(
        config_path: &str,
        tokenizer_path: &str,
        weights_path: &str,
        pooling: &str,
        max_length: Option<usize>,
        normalize: bool,
    ) -> PyResult<Self> {
        let pooling = Pooling::parse(pooling).map_err(PyValueError::new_err)?;
        let inner = BertEmbedder::from_files(
            Path::new(config_path),
            Path::new(tokenizer_path),
            Path::new(weights_path),
            pooling,
            max_length,
            normalize,
        )
        .map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn hidden_size(&self) -> usize {
        self.inner.hidden_size()
    }

    fn embed_batch<'py>(
        &self,
        py: Python<'py>,
        texts: Vec<String>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let n = texts.len();
        let dim = self.inner.hidden_size();
        let flat = py
            .allow_threads(|| self.inner.embed_batch(&texts))
            .map_err(PyValueError::new_err)?;
        let arr = numpy::ndarray::Array2::from_shape_vec((n, dim), flat)
            .map_err(|e| PyValueError::new_err(format!("shape error: {e}")))?;
        Ok(arr.into_pyarray(py))
    }
}

#[pymodule]
fn _candle_embed(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyBertEmbedder>()?;
    Ok(())
}
