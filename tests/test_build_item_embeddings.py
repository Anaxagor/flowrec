"""Exercise both local input paths of the item-embedding CLI without downloads."""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from flowrec.item_representation.base import ItemEmbeddingStore
from scripts import build_item_embeddings


def test_metadata_embeddings_use_review_k_core(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    reviews = tmp_path / "reviews.parquet"
    metadata = tmp_path / "metadata.parquet"
    output = tmp_path / "items.pt"
    # Removing user u3 leaves c with only one interaction.
    pd.DataFrame({
        "reviewerID": ["u1", "u1", "u2", "u2", "u2", "u3"],
        "asin": ["a", "b", "a", "b", "c", "c"],
        "unixReviewTime": range(6),
    }).to_parquet(reviews)
    pd.DataFrame({
        "parent_asin": ["a", "b", "c"],
        "title": ["Apple", "Berry", "Cherry"],
    }).to_parquet(metadata)
    monkeypatch.setattr(sys, "argv", [
        "build_item_embeddings.py", "--output-path", str(output),
        "--reviews-path", str(reviews), "--metadata-path", str(metadata),
        "--item-key", "parent_asin", "--review-item-key", "asin",
        "--min-user-interactions", "2", "--min-item-interactions", "2",
        "--embedder", "hashing", "--hashing-dim", "16",
    ])

    build_item_embeddings.main()

    store = ItemEmbeddingStore.load(output)
    assert store.item_ids == ["a", "b"]
    assert store.embeddings.shape == (2, 16)
    assert json.loads(output.with_suffix(".summary.json").read_text())["allowed_item_count"] == 2


def test_yambda_embeddings_use_filtered_listens(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    events = tmp_path / "listens.parquet"
    audio = tmp_path / "audio.parquet"
    output = tmp_path / "tracks.pt"
    pd.DataFrame({
        "uid": [1, 1],
        "item_id": [10, 20],
        "timestamp": [1_700_000_000, 1_700_000_001],
        "played_ratio_pct": [49, 50],
    }).to_parquet(events)
    pd.DataFrame({
        "item_id": [10, 20, 30],
        "normalized_embed": [[1.0, 0.0], [0.0, 1.0], [0.0, -1.0]],
    }).to_parquet(audio)
    monkeypatch.setattr(sys, "argv", [
        "build_item_embeddings.py", "--output-path", str(output),
        "--source", "yambda-audio", "--embeddings-path", str(audio),
        "--yambda-interactions-path", str(events), "--dataset-type", "flat",
        "--min-played-ratio-pct", "50",
    ])

    build_item_embeddings.main()

    store = ItemEmbeddingStore.load(output)
    assert store.item_ids == ["20"]
    assert store.embeddings.tolist() == [[0.0, 1.0]]
