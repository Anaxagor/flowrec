from types import SimpleNamespace
import json

import pandas as pd
import pytest
import torch

from flowrec.models.tiger import TigerModel
from scripts.beauty_conditional.inputs import prepare_archived_tiger
from scripts.beauty_conditional.evaluate import (
    SIDTrie,
    decode,
    evaluate_frozen,
    hypervolume,
    pareto,
    write_report,
)


def tiny_tiger():
    torch.manual_seed(4)
    torch.set_num_threads(1)
    mapping = {f"{i:03d}": [i // 12 + 1, i % 12 + 20] for i in range(120)}
    model = TigerModel(
        32,
        2,
        0,
        False,
        mapping,
        embedding_dim=12,
        num_heads=2,
        d_kv=6,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dim_feedforward=16,
        dropout=0,
    ).eval()
    prepare_archived_tiger(model)
    tokens = model.item_semantic_ids
    batch = dict(
        user_ids=torch.tensor([1, 2]),
        history_item_ids=torch.tensor([[0, 1, 1], [2, 4, 0]]),
        history_mask=torch.tensor([[0, 1, 1], [1, 1, 0]], dtype=torch.bool),
        target_item_ids=torch.tensor([10, 120]),
    )
    batch["history_token_ids"] = tokens[(batch["history_item_ids"] - 1).clamp_min(0)]
    batch["history_semantic_row_ids"] = batch["history_item_ids"] - 1
    batch["history_token_mask"] = batch["history_mask"].unsqueeze(2).expand(-1, -1, 2).contiguous()
    inputs = SimpleNamespace(
        tokens=tokens,
        tail=torch.arange(121) < 25,
        novelty=torch.linspace(0.01, 1, 121),
        vectors=torch.rand(121, 8),
        dm=SimpleNamespace(id2user=["", "u1", "u2"]),
    )
    return inputs, model, batch


def test_decoding_matches_original_tiger_and_exact_log_probs():
    inputs, model, batch = tiny_tiger()
    trie = SIDTrie(inputs.tokens, "cpu")
    with torch.inference_mode():
        actual, lp = decode(model, batch, trie, decoder="beam")
        reference = model.generate(
            batch, num_beams=10, num_return_sequences=10, exclude_seen_items=True
        )
        assert torch.equal(inputs.tokens[actual - 1], reference)
        for t in (0.5, 1, 2):
            selected, score = decode(model, batch, trie, decoder="beam", temperature=t)
            sids = inputs.tokens[selected - 1]
            logits = model.candidate_token_logits(batch, candidate_token_ids=sids)
            from scripts.beauty_conditional.train import EligibleTrie, unique_history
            expected = EligibleTrie(inputs.tokens, "cpu").transitions(
                logits / t, selected, unique_history(batch)
            )[0].sum(-1)
            torch.testing.assert_close(score, expected)
        drawn, _ = decode(
            model, batch, trie, decoder="sample", k=118, generator=torch.Generator().manual_seed(7)
        )
    assert all(len(set(row)) == 118 for row in drawn.tolist())
    assert 1 not in drawn[0] and 2 not in drawn[1] and 4 not in drawn[1]


def test_frozen_exports_and_resume(tmp_path):
    inputs, model, batch = tiny_tiger()
    args = dict(
        split="val",
        checkpoint="toy-checkpoint",
        output_dir=tmp_path,
        temperatures=(1,),
        alphas=(0, 8),
    )
    rows = evaluate_frozen(inputs, model, [batch], **args)
    assert rows == evaluate_frozen(inputs, model, [batch], **args)
    assert len(rows) == 4
    summaries = write_report(
        rows,
        tmp_path / "report",
        pools={"val": tmp_path / "frozen/val/beam100.parquet"},
        bootstrap_draws=25,
    )
    assert len(summaries) == 3
    frame = pd.read_csv(tmp_path / "report/points.csv")
    assert (frame.loc[frame.decoder == "rerank", "outside_fraction"] == 0).all()
    comparisons = pd.read_csv(tmp_path / "report/paired_bootstrap.csv")
    assert "hv" in set(comparisons.metric) and comparisons.valid_draws.max() == 25
    for row in rows:
        recs = pd.read_parquet(row["directory"] + "/recommendations.parquet")
        assert len(recs) == 20 and not recs.in_history.any()
        assert recs.groupby("user_id").item_id.nunique().tolist() == [10, 10]
        assert row["tail_users"] == 1
        assert (
            json.loads((tmp_path / "frozen/val/beam100.parquet.manifest.json").read_text())["users"]
            == 2
        )
    points = [(1.0, 0.1), (0.5, 0.5), (0.1, 1.0), (0.5, 0.2), (0.2, 0.3)]
    assert pareto(points) == [(0.1, 1.0), (0.5, 0.5), (1.0, 0.1)]
    assert hypervolume(points) == pytest.approx(0.35)


def test_archived_tiger_loads_distinct_input_and_output_weights():
    _, model, _ = tiny_tiger()
    model.model.lm_head.weight = model.model.shared.weight
    prepare_archived_tiger(model)
    with torch.no_grad():
        model.model.lm_head.weight.add_(1)
    assert not torch.equal(model.model.lm_head.weight, model.model.shared.weight)
