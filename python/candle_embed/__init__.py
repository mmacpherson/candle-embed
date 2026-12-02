"""Pure-Rust BERT sentence embeddings for Python via Candle (no onnxruntime)."""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import tempfile
import urllib.error
import urllib.request
from collections.abc import Iterable, Iterator
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from ._candle_embed import _BertEmbedder

PoolingMode = Literal["cls", "mean"]

DEFAULT_HF_ENDPOINT = "https://huggingface.co"
DOWNLOAD_TIMEOUT = 120.0

__all__ = ["PoolingMode", "TextEmbedding"]


def _cache_root(cache_dir: str | os.PathLike[str] | None = None) -> pathlib.Path:
    if cache_dir is not None:
        root = pathlib.Path(cache_dir)
    elif env_dir := os.environ.get("CANDLE_EMBED_CACHE_DIR"):
        root = pathlib.Path(env_dir)
    else:
        root = pathlib.Path.home() / ".cache" / "candle-embed"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _download_file(url: str, dest: pathlib.Path, *, required: bool = True) -> pathlib.Path | None:
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=dest.parent,
        prefix=f".{dest.name}.",
        suffix=".tmp",
        delete=False,
    ) as tmp:
        tmp_path = pathlib.Path(tmp.name)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "candle-embed/0.1"})
        if token := os.environ.get("HF_TOKEN"):
            req.add_header("Authorization", f"Bearer {token}")
        with urllib.request.urlopen(req, timeout=DOWNLOAD_TIMEOUT) as resp, open(tmp_path, "wb") as out:
            shutil.copyfileobj(resp, out)
        tmp_path.replace(dest)
        return dest
    except urllib.error.HTTPError as exc:
        if not required and exc.code == 404:
            return None
        raise
    finally:
        tmp_path.unlink(missing_ok=True)


def _detect_pooling(pooling_config_path: pathlib.Path | None) -> PoolingMode:
    if pooling_config_path is None or not pooling_config_path.exists():
        return "mean"
    cfg = json.loads(pooling_config_path.read_text(encoding="utf-8"))
    if cfg.get("pooling_mode_cls_token"):
        return "cls"
    return "mean"


def _detect_max_length(sbert_config_path: pathlib.Path | None) -> int | None:
    if sbert_config_path is None or not sbert_config_path.exists():
        return None
    cfg = json.loads(sbert_config_path.read_text(encoding="utf-8"))
    val = cfg.get("max_seq_length")
    return int(val) if isinstance(val, int) and val > 0 else None


class TextEmbedding:
    """CPU BERT sentence embedder backed by Candle (fastembed-compatible API).

    Accepts either a Hugging Face model repo id (e.g. ``"BAAI/bge-small-en-v1.5"``)
    or a local directory containing ``config.json``, ``tokenizer.json``, and
    ``model.safetensors``.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        *,
        revision: str = "main",
        cache_dir: str | os.PathLike[str] | None = None,
        pooling: PoolingMode | None = None,
        max_length: int | None = None,
        normalize: bool = True,
    ) -> None:
        self.model_name = model_name
        self.revision = revision

        local_dir = pathlib.Path(model_name)
        if local_dir.is_dir():
            config_path = local_dir / "config.json"
            tokenizer_path = local_dir / "tokenizer.json"
            weights_path = local_dir / "model.safetensors"
            pooling_cfg = local_dir / "1_Pooling" / "config.json"
            sbert_cfg = local_dir / "sentence_bert_config.json"
        else:
            endpoint = os.environ.get("HF_ENDPOINT", DEFAULT_HF_ENDPOINT).rstrip("/")
            safe_repo = model_name.replace("/", "--")
            model_dir = _cache_root(cache_dir) / f"{safe_repo}--{revision}"
            base_url = f"{endpoint}/{model_name}/resolve/{revision}"

            config_path = _download_file(f"{base_url}/config.json", model_dir / "config.json")
            tokenizer_path = _download_file(f"{base_url}/tokenizer.json", model_dir / "tokenizer.json")
            weights_path = _download_file(f"{base_url}/model.safetensors", model_dir / "model.safetensors")
            pooling_cfg = _download_file(
                f"{base_url}/1_Pooling/config.json",
                model_dir / "1_Pooling" / "config.json",
                required=False,
            )
            sbert_cfg = _download_file(
                f"{base_url}/sentence_bert_config.json",
                model_dir / "sentence_bert_config.json",
                required=False,
            )

        assert config_path is not None and tokenizer_path is not None and weights_path is not None
        resolved_pooling: PoolingMode = pooling if pooling is not None else _detect_pooling(pooling_cfg)
        resolved_max_length = max_length if max_length is not None else _detect_max_length(sbert_cfg)

        self.pooling = resolved_pooling
        self.max_length = resolved_max_length
        self.normalize = normalize
        self._embedder = _BertEmbedder(
            str(config_path),
            str(tokenizer_path),
            str(weights_path),
            pooling=resolved_pooling,
            max_length=resolved_max_length,
            normalize=normalize,
        )
        self.dim: int = self._embedder.hidden_size

    def embed_batch(self, documents: Iterable[str]) -> NDArray[np.float32]:
        """Embed a sequence of texts and return a 2D ``(n, dim)`` float32 array."""
        texts = list(documents)
        result: NDArray[np.float32] = self._embedder.embed_batch(texts)
        return result

    def embed(
        self,
        documents: Iterable[str],
        batch_size: int = 32,
    ) -> Iterator[NDArray[np.float32]]:
        """Yield one 1D ``(dim,)`` float32 embedding per document (fastembed-compatible)."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        batch: list[str] = []
        for doc in documents:
            batch.append(doc)
            if len(batch) >= batch_size:
                vecs = self.embed_batch(batch)
                yield from vecs
                batch.clear()
        if batch:
            vecs = self.embed_batch(batch)
            yield from vecs
