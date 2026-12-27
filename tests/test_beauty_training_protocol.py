"""Regression checks for matched runs across seeds and objectives."""

import pytest
import torch
from scripts.beauty_conditional import classic_full as fit, curriculum, pareto_test as test_run


def test_epochs_do_not_replay_after_seed_shift():
    def order(seed, epoch):
        return torch.cat(fit.epoch_rows(131413, seed, epoch))

    a = order(42, 8)
    assert torch.equal(a, order(42, 8))
    assert torch.equal(a.sort().values, torch.arange(131413))
    assert not torch.equal(a, order(43, 7))
    assert not torch.equal(a, order(44, 6))


def test_disjoint_reproducible_sampling_and_order_keys_over_all_runs():
    keys = [k for seed in (42, 43, 44) for epoch in range(1, 501) for k in fit.epoch_seeds(seed, epoch)]
    assert len(set(keys)) == len(keys) == 3000
    assert min(keys) >= 0 and max(keys) < 2**32
    assert not set(keys).intersection({42, 43, 44, 1742})

    def omega(s, e):
        torch.manual_seed(fit.epoch_seeds(s, e)[1])
        return torch.rand(2048)

    assert torch.equal(omega(42, 8), omega(42, 8))
    assert not torch.equal(omega(42, 8), omega(43, 7))


@pytest.mark.parametrize(
    "step,want",
    [(0, -1.0), (65, -0.8), (325, 0.0), (585, 0.8), (649, 324 / 325), (650, 1.0), (651, 1.0), (1001, 1.0)],
)
def test_curriculum_spans_ten_complete_epochs(step, want):
    assert curriculum.alpha(step) == pytest.approx(want)


def rows(hvs):
    return [dict(epoch=i, beam_hv=h, beam_tail_ndcg=1 / i) for i, h in enumerate(hvs, 1)]


def test_patience_does_not_count_first_ten_epochs_or_reset_on_ties():
    assert not fit.stopping(rows([0.019] * 14), 0.018)
    assert fit.stopping(rows([0.019] * 15), 0.018)


def test_one_micro_gain_resets_patience():
    h = [0.019] * 14 + [0.019001] * 5
    assert not fit.stopping(rows(h[:15]), 0.018)
    assert not fit.stopping(rows(h), 0.018)
    assert fit.stopping(rows(h + [0.019001]), 0.018)


@pytest.mark.parametrize(
    "select",
    [
        fit.select_epoch,
        test_run.classic_selector(dict(monitor=fit.MONITOR, selection_rule=fit.SELECTION_RULE)),
    ],
)
def test_checkpoint_uses_largest_hv_even_if_tail_is_worse(select):
    history = rows([0.019, 0.019001, 0.019001, 0.01899])
    assert select(history)["epoch"] == 2


def test_conditional_eval_requires_matching_model_code():
    from pathlib import Path
    from flowrec.evaluation.topk_recommendations import sha256_file

    root = Path(test_run.__file__).resolve().parents[2]
    sources = {
        file: sha256_file(root / file)
        for file in (
            "flowrec/models/tiger.py",
            "scripts/beauty_conditional/rt_model.py",
            "scripts/beauty_conditional/inputs.py",
            "scripts/mor_amazon/inputs.py",
        )
    }
    cfg = dict(conditional=True, source=sources)
    assert test_run.inference_sources(cfg) == sources
    sources["scripts/beauty_conditional/rt_model.py"] = "changed"
    with pytest.raises(ValueError, match="rt_model"):
        test_run.inference_sources(cfg)
    assert "scripts/beauty_conditional/rt_model.py" not in test_run.inference_sources(
        dict(cfg, conditional=False)
    )
    sources["flowrec/models/tiger.py"] = "changed"
    with pytest.raises(ValueError, match="tiger"):
        test_run.inference_sources(dict(cfg, conditional=False))


def test_metrics_only_grid_matches_dumps(tmp_path):
    from test_beauty_conditional_evaluation import tiny_tiger

    inputs, base, batch = tiny_tiger()
    model = fit.RTConditionalTiger(base, injection="output_concat").eval()
    options = dict(
        split="validation", checkpoint="example", output_dir=tmp_path, omegas=[0.0, 1.0], decoders=("beam",)
    )
    full = fit.evaluate_grid(inputs, model, [batch], run="full", **options)
    metrics = fit.evaluate_grid(inputs, model, [batch], run="light", metrics_only=True, **options)
    assert list((tmp_path / "full").rglob("recommendations.parquet"))
    assert not list((tmp_path / "light").rglob("*.parquet"))
    for left, right in zip(full, metrics):
        for key in ["users", "omega", "ndcg", "ndcg5", "novelty", "ild", "tail_ndcg", "tail_users"]:
            assert left[key] == right[key]


def test_restart_after_epoch_reuses_weights_and_log(tmp_path):
    from test_beauty_conditional_evaluation import tiny_tiger
    from scripts.beauty_conditional.train import ConditionalTiger, EligibleTrie

    inputs, base, _ = tiny_tiger()
    inputs.model = base
    path = tmp_path / "seed-42" / "F1_db"
    path.mkdir(parents=True)
    (tmp_path / "initial").mkdir()
    (tmp_path / "initial/validation-0.json").write_text('{"ndcg5": 0.1}')
    cfg = tmp_path / "config.json"
    cfg.write_text("{}")
    (path / "calibration.json").write_text('{"lambda_aux": 0.1}')
    log = path / "epoch-1.jsonl"
    log.write_text("original")
    m = ConditionalTiger(base, conditional=False)
    params = list(m.parameters())
    opt = torch.optim.AdamW(params, lr=fit.BASE_LR["tiger"])
    meta = dict(
        seed=42,
        reward="F1",
        method="db",
        config=fit.sha256_file(cfg),
        architecture={"fixed_omega": 0.5},
        parameters=sum(p.numel() for p in params),
    )
    payload = dict(
        epoch=1, step=2, lambda_aux=0.1, model=m.state_dict(), meta=meta, optimizer=opt.state_dict()
    )
    torch.save(payload, path / "epoch-1.pt")

    def validate(model, directory, step, checkpoint):
        assert step == 2
        return dict(checkpoint=fit.sha256_file(checkpoint), ndcg5=0.11, beam_hv=None, tail_ndcg=None)

    args = fit.parse_args(
        ["--smoke", "--device=cpu", "--fixed-omega=.5", "--historical-beam", "--root=.", "--output=."]
    )
    result = fit.train_cell(
        inputs, EligibleTrie(inputs.tokens, "cpu"), None, 64, validate, path, 42, "db", args, None
    )
    assert result["steps"] == 2 and result["epochs"] == 1
    assert log.read_text() == "original"


def test_restore_rejects_mismatched_training_metadata(tmp_path):
    checkpoint = tmp_path / "best.pt"
    torch.save(dict(meta={"seed": 42}, epoch=1, lambda_aux=0.3), checkpoint)
    info = dict(best_epoch=1, lambda_aux=0.3)
    with pytest.raises(ValueError, match="metadata"):
        test_run.restore(None, checkpoint, {"seed": 43}, info, "cpu")
    with pytest.raises(ValueError, match="Auxiliary weight"):
        test_run.restore(None, checkpoint, {"seed": 42}, dict(info, lambda_aux=0.4), "cpu")


def test_matched_epoch_streams_across_launchers():
    from scripts.beauty_conditional import pareto_full
    from scripts.mor_amazon import train
    keys = [train.epoch_keys(s, e) for s, e in [(42, 8), (43, 7), (44, 6)]]
    assert len({key for streams in keys for key in streams}) == 9
    for s, e in [(42, 8), (43, 7), (44, 6)]:
        expected = torch.cat(fit.epoch_rows(2100, s, e))
        for module in (train, pareto_full):
            assert torch.equal(torch.cat(module.epoch_rows(2100, s, e)), expected)
