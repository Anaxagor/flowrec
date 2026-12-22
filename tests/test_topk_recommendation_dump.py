from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from flowrec.evaluation.topk_recommendations import TopKRecommendationWriter
from flowrec.ft_methods.sft.config import SFTConfig
from flowrec.ft_methods.sft.method import SFTMethod


class _GeneratingModel:
    def __init__(self, generated: torch.Tensor) -> None:
        self.generated = generated
        self.generate_calls = 0

    def generate(self, batch, **kwargs):
        del batch, kwargs
        self.generate_calls += 1
        return self.generated


def test_generation_observer_reuses_metric_generation() -> None:
    generated = torch.tensor([[[1, 2], [3, 4]]])
    observed: list[tuple[dict, torch.Tensor]] = []
    method = SFTMethod(
        SFTConfig(
            generation_topk=(1, 2),
            generation_num_beams=2,
            generation_num_return_sequences=2,
        ),
        generation_observer=lambda batch, token_ids: observed.append((batch, token_ids.clone())),
    )
    model = _GeneratingModel(generated)
    batch = {
        "target_token_ids": torch.tensor([[1, 2]]),
        "target_token_mask": torch.tensor([[True, True]]),
    }

    method._compute_generation_metrics(model, batch, extra={})

    assert model.generate_calls == 1
    assert len(observed) == 1
    assert observed[0][0] is batch
    assert torch.equal(observed[0][1], generated)


def test_writer_streams_rec_shift_compatible_rows_and_manifest(tmp_path: Path) -> None:
    import pyarrow.parquet as pq

    output = tmp_path / "test_topk_recs.parquet"
    writer = TopKRecommendationWriter(
        output_path=output,
        dataset="beauty_2023",
        model_tag="subtb_rp4_rho1_s42",
        item_semantic_ids=torch.tensor([[1, 2], [3, 4], [5, 6]]),
        item_id_by_semantic_row=torch.tensor([11, 22, 33]),
        manifest={"checkpoint_path": "/runs/best.pt", "checkpoint_sha256": "abc"},
    )
    batch = {
        "raw_user_ids": ["u1", "u2"],
        "history_item_ids": torch.tensor([[0, 22], [11, 0]]),
        "history_mask": torch.tensor([[False, True], [True, False]]),
    }
    generated = torch.tensor(
        [
            [[1, 2], [3, 4]],
            [[5, 6], [1, 2]],
        ]
    )

    writer.observe(batch, generated)
    writer.finalize()

    frame = pq.read_table(output).to_pandas()
    frame["semantic_id"] = frame["semantic_id"].map(list)
    assert frame.to_dict("records") == [
        {
            "dataset": "beauty_2023",
            "model_tag": "subtb_rp4_rho1_s42",
            "user_id": "u1",
            "rank": 1,
            "item_id": 11,
            "semantic_id": [1, 2],
            "in_history": False,
        },
        {
            "dataset": "beauty_2023",
            "model_tag": "subtb_rp4_rho1_s42",
            "user_id": "u1",
            "rank": 2,
            "item_id": 22,
            "semantic_id": [3, 4],
            "in_history": True,
        },
        {
            "dataset": "beauty_2023",
            "model_tag": "subtb_rp4_rho1_s42",
            "user_id": "u2",
            "rank": 1,
            "item_id": 33,
            "semantic_id": [5, 6],
            "in_history": False,
        },
        {
            "dataset": "beauty_2023",
            "model_tag": "subtb_rp4_rho1_s42",
            "user_id": "u2",
            "rank": 2,
            "item_id": 11,
            "semantic_id": [1, 2],
            "in_history": True,
        },
    ]
    manifest = json.loads(output.with_suffix(".parquet.manifest.json").read_text())
    assert manifest["num_users"] == 2
    assert manifest["num_rows"] == 4
    assert manifest["top_k"] == 2
    assert manifest["checkpoint_sha256"] == "abc"
    from scripts.beauty_conditional.pareto_test import verify_export
    assert verify_export(output, {"checkpoint_sha256": "abc"}) == manifest["rec_sha256"]
    with pytest.raises(ValueError, match="provenance"):
        verify_export(output, {"checkpoint_sha256": "different"})
    output.write_bytes(b"replaced")
    with pytest.raises(ValueError, match="checksum"):
        verify_export(output, {"checkpoint_sha256": "abc"})


def test_writer_abort_does_not_publish_partial_output(tmp_path: Path) -> None:
    output = tmp_path / "test_topk_recs.parquet"
    writer = TopKRecommendationWriter(
        output_path=output,
        dataset="beauty_2023",
        model_tag="model",
        item_semantic_ids=torch.tensor([[1, 2]]),
        item_id_by_semantic_row=torch.tensor([11]),
    )
    writer.observe(
        {
            "raw_user_ids": ["u1"],
            "history_item_ids": torch.tensor([[0]]),
            "history_mask": torch.tensor([[False]]),
        },
        torch.tensor([[[1, 2]]]),
    )

    writer.abort()

    assert not output.exists()
    assert not output.with_suffix(".parquet.manifest.json").exists()
    assert list(tmp_path.iterdir()) == []


def test_writer_rejects_generated_ids_outside_catalog(tmp_path: Path) -> None:
    writer = TopKRecommendationWriter(
        output_path=tmp_path / "recs.parquet",
        dataset="beauty_2023",
        model_tag="model",
        item_semantic_ids=torch.tensor([[1, 2]]),
        item_id_by_semantic_row=torch.tensor([11]),
    )

    with pytest.raises(ValueError, match="not present in the item catalog"):
        writer.observe(
            {
                "raw_user_ids": ["u1"],
                "history_item_ids": torch.tensor([[0]]),
                "history_mask": torch.tensor([[False]]),
            },
            torch.tensor([[[9, 9]]]),
        )
    writer.abort()


def test_writer_maps_internal_user_ids_when_raw_ids_are_not_in_batch(tmp_path: Path) -> None:
    import pyarrow.parquet as pq

    output = tmp_path / "tensorized_topk.parquet"
    writer = TopKRecommendationWriter(
        output_path=output,
        dataset="beauty_2023",
        model_tag="model",
        item_semantic_ids=torch.tensor([[1, 2]]),
        item_id_by_semantic_row=torch.tensor([11]),
        raw_user_id_by_user_id=["raw-u0", "raw-u1", "raw-u2"],
    )
    writer.observe(
        {
            "user_ids": torch.tensor([2]),
            "history_item_ids": torch.tensor([[0]]),
            "history_mask": torch.tensor([[False]]),
        },
        torch.tensor([[[1, 2]]]),
    )
    writer.finalize()

    assert pq.read_table(output, columns=["user_id"]).column("user_id").to_pylist() == [
        "raw-u2"
    ]


def test_out_of_range_token_cannot_alias_a_catalog_key(tmp_path):
    writer = TopKRecommendationWriter(
        output_path=tmp_path / "recommendations.parquet",
        dataset="beauty",
        model_tag="test",
        item_semantic_ids=torch.tensor([[2, 257, 513, 1024]]),
        item_id_by_semantic_row=torch.tensor([10]),
    )
    # 2305 would spill a high bit into the first field of the packed key.
    with pytest.raises(ValueError, match="not present in the item catalog"):
        writer._item_ids(torch.tensor([[[1, 2305, 513, 1024]]]))
