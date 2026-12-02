# candle-embed

Lightweight pure-Rust BERT sentence embeddings for Python via Hugging Face
[Candle](https://github.com/huggingface/candle) and `tokenizers`, shipped as a
single `cp311-abi3` wheel (Python 3.11+) with **no `onnxruntime` and no PyTorch**.

```python
from candle_embed import TextEmbedding

model = TextEmbedding("BAAI/bge-small-en-v1.5")
vecs = list(model.embed(["Represent this sentence for searching relevant passages: payment"]))
```

## Features
- Drop-in `TextEmbedding(model_name).embed(...)` API compatible with `fastembed`
- Automatic `1_Pooling/config.json` (`cls` vs masked `mean`) and `sentence_bert_config.json` (`max_seq_length`) detection
- Pure Rust CPU inference (`candle-core` + `candle-transformers` + `tokenizers` with `fancy-regex`) — zero C/OpenSSL/ONNX Runtime dependencies
- Single `cp311-abi3` wheel supporting Python 3.11–3.15+
