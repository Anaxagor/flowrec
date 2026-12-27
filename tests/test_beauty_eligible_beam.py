import json
from pathlib import Path

import numpy as np

import pandas as pd
import pytest
import torch

from scripts.beauty_conditional.evaluate import Evaluator, SIDTrie, decode, evaluate_frozen
from scripts.beauty_conditional.rt_model import RTConditionalTiger, evaluate_grid
from scripts.beauty_conditional.train import EligibleTrie, unique_history
from test_beauty_conditional_evaluation import tiny_tiger


def history_batch(inputs, batch, histories):
    history = torch.tensor(histories)
    mask = history.ne(0)
    return dict(
        batch,
        history_item_ids=history,
        history_mask=mask,
        history_semantic_row_ids=history - 1,
        history_token_ids=inputs.tokens[(history - 1).clamp_min(0)],
        history_token_mask=mask[:, :, None].expand(-1, -1, inputs.tokens.size(1)).contiguous(),
    )


def brute_scores(inputs, model, batch, temperature):
    """Enumerate eligible labels by item and prefix without using either trie."""
    tokens = inputs.tokens
    b = len(batch["user_ids"])
    logits = (
        model.candidate_token_logits(batch, candidate_token_ids=tokens.expand(b, -1, -1))
        / temperature
    )
    scores = torch.full((b, len(tokens)), -torch.inf)
    for u in range(b):
        seen = set(batch["history_item_ids"][u, batch["history_mask"][u]].tolist())
        eligible = [i for i in range(len(tokens)) if i + 1 not in seen]
        for i in eligible:
            score = 0.0
            for d, t in enumerate(tokens[i]):
                children = sorted(
                    {
                        int(tokens[j, d])
                        for j in eligible
                        if torch.equal(tokens[j, :d], tokens[i, :d])
                    }
                )
                score += logits[u, i, d, t] - logits[u, i, d, children].logsumexp(0)
            scores[u, i] = score
    return scores


@torch.inference_mode()
def test_normalized_beam_matches_brute_force_singletons_and_training_policy():
    inputs, model, batch = tiny_tiger()
    batch = history_batch(inputs, batch, [[1, *range(1, 12)], [2, 2, *range(22, 32)]])
    trie = SIDTrie(inputs.tokens, "cpu")
    train_trie = EligibleTrie(inputs.tokens, "cpu")
    for t in (0.5, 1.0, 2.0):
        exact = brute_scores(inputs, model, batch, t)
        torch.testing.assert_close(exact.exp().sum(1), torch.ones(2))
        for width in (10, 100):
            ids, score = decode(
                model, batch, trie, decoder="beam", k=width, temperature=t, normalized=True
            )
            selected, ordering = exact.topk(width)
            assert torch.equal(ids, ordering + 1)
            torch.testing.assert_close(score, selected)
            logits = model.candidate_token_logits(batch, candidate_token_ids=inputs.tokens[ids - 1])
            transitions, _, _ = train_trie.transitions(logits / t, ids, unique_history(batch))
            torch.testing.assert_close(score, transitions.sum(-1))
    # A single eligible leaf is reached with probability one.
    only_one = history_batch(inputs, batch, [list(range(1, 120)), list(range(2, 121))])
    ids, score = decode(model, only_one, trie, decoder="beam", k=1, normalized=True)
    assert ids[:, 0].tolist() == [120, 1] and torch.equal(score, torch.zeros_like(score))
    # k > live prefixes at the first level: all-masked dead beams must not create NaNs.
    one_root = history_batch(inputs, batch, [list(range(1, 109)), list(range(13, 121))])
    ids, score = decode(model, one_root, trie, decoder="beam", k=10, normalized=True)
    assert torch.isfinite(score).all() and (ids[0] > 108).all() and (ids[1] <= 12).all()
    draws = [
        decode(
            model,
            batch,
            trie,
            decoder="sample",
            k=10,
            temperature=0.75,
            normalized=v,
            generator=torch.Generator().manual_seed(7),
        )[0]
        for v in (False, True)
    ]
    assert torch.equal(*draws)


def test_pool_rerank_and_rt_exports_bind_score_normalization(tmp_path):
    inputs, model, batch = tiny_tiger()
    opts = dict(
        split="validation",
        checkpoint="toy-sft",
        temperatures=(1,),
        alphas=(0, 0.25, 0.5, 1, 2, 4, 8),
    )
    old, new = tmp_path / "old", tmp_path / "normalized"
    evaluate_frozen(inputs, model, [batch], output_dir=old, **opts)
    # Untagged beam receipts cannot be reused under the corrected protocol.
    for path in old.rglob("*.json"):
        receipt = json.loads(path.read_text())
        receipt.pop("beam_normalization", None)
        receipt.pop("token_normalization", None)
        path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="Different evaluation"):
        evaluate_frozen(inputs, model, [batch], output_dir=old, **opts)
    rows = evaluate_frozen(inputs, model, [batch], output_dir=new, normalized=True, **opts)
    assert rows == evaluate_frozen(inputs, model, [batch], output_dir=new, normalized=True, **opts)
    with pytest.raises(ValueError, match="Different evaluation"):
        evaluate_frozen(inputs, model, [batch], output_dir=old, normalized=True, **opts)
    with pytest.raises(ValueError, match="eligible_children"):
        evaluate_frozen(inputs, model, [batch], output_dir=new, normalized=False, **opts)
    point = Evaluator(
        inputs, model, [batch], "frozen", "validation", "toy-sft", new, 42, normalized=True
    )
    with pytest.raises(ValueError, match="Incompatible Beam-100"):
        point.point("rerank", alpha=0, pool=old / "frozen/validation/beam100.parquet")
    pool_path = new / "frozen/validation/beam100.parquet"
    meta = json.loads(pool_path.with_suffix(".parquet.manifest.json").read_text())
    assert meta["beam_normalization"] == meta["token_normalization"] == "eligible_children"
    pool = pd.read_parquet(pool_path)
    for row in rows:
        rec = pd.read_parquet(row["directory"] + "/recommendations.parquet")
        sidecar = json.loads(
            (Path(row["directory"]) / "recommendations.parquet.manifest.json").read_text()
        )
        assert row["beam_normalization"] == sidecar["beam_normalization"] == "eligible_children"
        if row["alpha"] is not None:
            ids = torch.from_numpy(np.stack(pool.item_ids))
            scores = (
                torch.from_numpy(np.stack(pool.log_probabilities)).double()
                + row["alpha"] * inputs.novelty[ids].double().log()
            )
            expected = ids.gather(1, scores.argsort(dim=1, descending=True, stable=True)[:, :10])
            assert rec.item_id.tolist() == expected.flatten().tolist()
    rt = RTConditionalTiger(model).eval()
    rt_rows = evaluate_grid(
        inputs,
        rt,
        [batch],
        run="rt",
        split="validation",
        checkpoint="rt",
        output_dir=new,
        omegas=(0.0, 1.0),
        normalized=True,
    )
    assert all(r["beam_normalization"] == "eligible_children" for r in rt_rows)


def test_beam_cannot_disable_constraints_or_normalization():
    from flowrec.models.sid_beam import eligible_log_probs
    inputs, model, batch = tiny_tiger()
    with pytest.raises(ValueError, match="valid semantic-ID"):
        model.generate(batch, num_beams=10, constrain_valid_sequences=False)
    with pytest.raises(ValueError, match="eligible_children"):
        decode(model, batch, SIDTrie(inputs.tokens, "cpu"), decoder="beam", normalized=False)
    scores = torch.tensor([[-torch.inf, -torch.inf], [-100., -torch.inf], [3., 1.]])
    probs = eligible_log_probs(scores).exp()
    torch.testing.assert_close(probs.sum(-1), torch.tensor([0., 1., 1.]))


@torch.inference_mode()
def test_paired_ablation_keeps_constraints_and_charges_full_vocabulary_mass():
    from flowrec.evaluation.sid_decoding import paired_beam

    inputs, model, batch = tiny_tiger()
    batch = history_batch(inputs, batch, [[1, 2, 2], [4, 9, 15]])
    trie = SIDTrie(inputs.tokens, "cpu")
    pair = paired_beam(model, batch, trie, num_beams=120, num_return_sequences=20)
    expected = decode(model, batch, trie, decoder="beam", num_beams=120, num_return_sequences=20)
    for got, default in zip(pair["eligible_children"], expected):
        torch.testing.assert_close(got, default, rtol=0, atol=0)
    # Independent reference, all SID paths before exclusion, no pruning.
    paths = inputs.tokens.expand(2, -1, -1)
    logits = model.candidate_token_logits(batch, candidate_token_ids=paths)
    scores = logits.log_softmax(-1).gather(-1, paths[..., None]).squeeze(-1).sum(-1)
    scores.scatter_(1, batch["history_item_ids"]-1, -torch.inf)
    reference, ranking = scores.topk(20)
    ids, lp = pair["full_vocabulary"]
    torch.testing.assert_close(lp, reference, rtol=1e-5, atol=1e-5)
    assert torch.equal(ids, ranking+1)
    for items, values in pair.values():
        assert not (items[:, :, None] == batch["history_item_ids"][:, None, :]).any()
        assert torch.isfinite(values).all()
        assert items.sort(1).values.diff(dim=1).gt(0).all()


def test_paired_singleton_and_no_sampling_override():
    from flowrec.evaluation.sid_decoding import paired_beam

    inputs, model, batch = tiny_tiger()
    trie = SIDTrie(inputs.tokens, "cpu")
    one = history_batch(inputs, batch, [list(range(1,120)), list(range(2,121))])
    pair = paired_beam(model, one, trie, num_beams=10, num_return_sequences=1)
    assert torch.equal(pair["eligible_children"][0], pair["full_vocabulary"][0])
    assert pair["eligible_children"][1].eq(0).all()
    assert pair["full_vocabulary"][1].lt(0).all()
    with pytest.raises(TypeError):
        decode(model, one, trie, decoder="sample", normalization="full_vocabulary")
    with pytest.raises(ValueError, match="eval"):
        paired_beam(model.train(), batch, trie, num_beams=10, num_return_sequences=1)
