# candle-embed

[![CI](https://github.com/mmacpherson/candle-embed/actions/workflows/ci.yml/badge.svg)](https://github.com/mmacpherson/candle-embed/actions/workflows/ci.yml)

[![PyPI](https://img.shields.io/pypi/v/candle-embed.svg)](https://pypi.org/project/candle-embed/)
[![Python versions](https://img.shields.io/pypi/pyversions/candle-embed.svg)](https://pypi.org/project/candle-embed/)
[![Downloads](https://img.shields.io/pypi/dm/candle-embed.svg)](https://pypi.org/project/candle-embed/)

[![License](https://img.shields.io/github/license/mmacpherson/candle-embed.svg)](https://github.com/mmacpherson/candle-embed/blob/main/LICENSE)
[![Operating System](https://img.shields.io/badge/OS-Linux_%7C_macOS_%7C_Windows-blue)](https://pypi.org/project/candle-embed/)
[![Built with uv](https://img.shields.io/badge/Built%20with-uv-purple.svg)](https://github.com/astral-sh/uv)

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
