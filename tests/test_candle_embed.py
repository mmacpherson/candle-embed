"""Offline unit tests for candle-embed using a tiny synthetic BERT model."""

from __future__ import annotations

import json
import pathlib
import struct

import numpy as np
import pytest

from candle_embed import TextEmbedding


def _write_safetensors(path: pathlib.Path, tensors: dict[str, np.ndarray]) -> None:
    """Serialize float32 numpy arrays to the Hugging Face safetensors format."""
    header: dict[str, dict[str, object]] = {}
    chunks: list[bytes] = []
    offset = 0
    for name, arr in tensors.items():
        data = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
        header[name] = {
            "dtype": "F32",
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(data)],
        }
        chunks.append(data)
        offset += len(data)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for chunk in chunks:
            f.write(chunk)


def _make_tiny_bert_dir(
    tmp_path: pathlib.Path,
    *,
    prefix: str = "",
    pooling_cls: bool = False,
    max_seq_length: int | None = None,
) -> pathlib.Path:
    """Create a valid 1-layer, 16-dim synthetic BERT model directory on disk."""
    model_dir = tmp_path / f"tiny-bert-{prefix or 'plain'}-{'cls' if pooling_cls else 'mean'}"
    model_dir.mkdir(parents=True, exist_ok=True)

    vocab = {
        "[PAD]": 0,
        "[UNK]": 1,
        "[CLS]": 2,
        "[SEP]": 3,
        "hello": 4,
        "world": 5,
        "payment": 6,
        "credit": 7,
        "card": 8,
        "bird": 9,
    }
    hidden = 16
    inter = 32
    max_pos = 32

    config = {
        "architectures": ["BertModel"],
        "model_type": "bert",
        "vocab_size": len(vocab),
        "hidden_size": hidden,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "intermediate_size": inter,
        "hidden_act": "gelu",
        "hidden_dropout_prob": 0.0,
        "attention_probs_dropout_prob": 0.0,
        "max_position_embeddings": max_pos,
        "type_vocab_size": 2,
        "initializer_range": 0.02,
        "layer_norm_eps": 1e-12,
        "pad_token_id": 0,
        "position_embedding_type": "absolute",
    }
    (model_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")

    tokenizer = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {"id": 0, "content": "[PAD]", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": 1, "content": "[UNK]", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": 2, "content": "[CLS]", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": 3, "content": "[SEP]", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        ],
        "normalizer": {"type": "Lowercase"},
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                {"SpecialToken": {"id": "[CLS]", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "[SEP]", "type_id": 0}},
            ],
            "pair": [
                {"SpecialToken": {"id": "[CLS]", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "[SEP]", "type_id": 0}},
                {"Sequence": {"id": "B", "type_id": 1}},
                {"SpecialToken": {"id": "[SEP]", "type_id": 1}},
            ],
            "special_tokens": {
                "[CLS]": {"id": "[CLS]", "ids": [2], "tokens": ["[CLS]"]},
                "[SEP]": {"id": "[SEP]", "ids": [3], "tokens": ["[SEP]"]},
            },
        },
        "decoder": None,
        "model": {
            "type": "WordLevel",
            "vocab": vocab,
            "unk_token": "[UNK]",
        },
    }
    (model_dir / "tokenizer.json").write_text(json.dumps(tokenizer), encoding="utf-8")

    rng = np.random.default_rng(12345)
    p = f"{prefix}." if prefix else ""
    tensors = {
        f"{p}embeddings.word_embeddings.weight": rng.normal(0, 0.1, (len(vocab), hidden)),
        f"{p}embeddings.position_embeddings.weight": rng.normal(0, 0.05, (max_pos, hidden)),
        f"{p}embeddings.token_type_embeddings.weight": rng.normal(0, 0.02, (2, hidden)),
        f"{p}embeddings.LayerNorm.weight": np.ones(hidden),
        f"{p}embeddings.LayerNorm.bias": np.zeros(hidden),
        f"{p}encoder.layer.0.attention.self.query.weight": rng.normal(0, 0.1, (hidden, hidden)),
        f"{p}encoder.layer.0.attention.self.query.bias": np.zeros(hidden),
        f"{p}encoder.layer.0.attention.self.key.weight": rng.normal(0, 0.1, (hidden, hidden)),
        f"{p}encoder.layer.0.attention.self.key.bias": np.zeros(hidden),
        f"{p}encoder.layer.0.attention.self.value.weight": rng.normal(0, 0.1, (hidden, hidden)),
        f"{p}encoder.layer.0.attention.self.value.bias": np.zeros(hidden),
        f"{p}encoder.layer.0.attention.output.dense.weight": rng.normal(0, 0.1, (hidden, hidden)),
        f"{p}encoder.layer.0.attention.output.dense.bias": np.zeros(hidden),
        f"{p}encoder.layer.0.attention.output.LayerNorm.weight": np.ones(hidden),
        f"{p}encoder.layer.0.attention.output.LayerNorm.bias": np.zeros(hidden),
        f"{p}encoder.layer.0.intermediate.dense.weight": rng.normal(0, 0.1, (inter, hidden)),
        f"{p}encoder.layer.0.intermediate.dense.bias": np.zeros(inter),
        f"{p}encoder.layer.0.output.dense.weight": rng.normal(0, 0.1, (hidden, inter)),
        f"{p}encoder.layer.0.output.dense.bias": np.zeros(hidden),
        f"{p}encoder.layer.0.output.LayerNorm.weight": np.ones(hidden),
        f"{p}encoder.layer.0.output.LayerNorm.bias": np.zeros(hidden),
    }
    _write_safetensors(model_dir / "model.safetensors", tensors)

    pooling_dir = model_dir / "1_Pooling"
    pooling_dir.mkdir()
    (pooling_dir / "config.json").write_text(
        json.dumps(
            {
                "pooling_mode_cls_token": pooling_cls,
                "pooling_mode_mean_tokens": not pooling_cls,
            }
        ),
        encoding="utf-8",
    )
    if max_seq_length is not None:
        (model_dir / "sentence_bert_config.json").write_text(
            json.dumps({"max_seq_length": max_seq_length}), encoding="utf-8"
        )
    return model_dir


@pytest.mark.parametrize("pooling_cls", [False, True])
def test_embed_and_padding_invariance(tmp_path: pathlib.Path, pooling_cls: bool) -> None:
    model_dir = _make_tiny_bert_dir(tmp_path, pooling_cls=pooling_cls)
    model = TextEmbedding(str(model_dir))
    assert model.dim == 16
    assert model.pooling == ("cls" if pooling_cls else "mean")

    single = model.embed_batch(["hello"])
    batched = model.embed_batch(["hello", "payment credit card bird world"])

    assert single.shape == (1, 16)
    assert batched.shape == (2, 16)
    assert single.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(batched, axis=1), 1.0, atol=1e-5)
    # Attention mask must prevent right-padding from perturbing the shorter sequence
    np.testing.assert_allclose(single[0], batched[0], atol=1e-5)
    assert not np.allclose(batched[0], batched[1], atol=1e-3)


def test_bert_prefix_and_generator_api(tmp_path: pathlib.Path) -> None:
    model_dir = _make_tiny_bert_dir(tmp_path, prefix="bert", max_seq_length=16)
    model = TextEmbedding(str(model_dir))
    assert model.max_length == 16

    texts = ["hello", "world", "payment credit card"]
    streamed = list(model.embed(texts, batch_size=2))
    assert len(streamed) == 3
    for vec in streamed:
        assert vec.shape == (16,)
        assert vec.dtype == np.float32
        np.testing.assert_allclose(np.linalg.norm(vec), 1.0, atol=1e-5)

    assert list(model.embed([])) == []


def test_unnormalized_and_validation_errors(tmp_path: pathlib.Path) -> None:
    model_dir = _make_tiny_bert_dir(tmp_path)
    raw = TextEmbedding(str(model_dir), normalize=False)
    vec = raw.embed_batch(["hello"])[0]
    assert not np.isclose(np.linalg.norm(vec), 1.0, atol=1e-3)

    with pytest.raises(ValueError, match="batch_size"):
        list(raw.embed(["hello"], batch_size=0))

    with pytest.raises(ValueError, match="unsupported pooling"):
        TextEmbedding(str(model_dir), pooling="max")  # type: ignore[arg-type]
