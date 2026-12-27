"""Small exact checks for the Beauty loss comparison."""
import math

import pytest
import torch

from scripts.beauty_conditional import classic_full as fit, curriculum, pareto_test
from scripts.beauty_conditional.evaluate import decode
from scripts.beauty_conditional.train import EligibleTrie
from test_beauty_conditional_evaluation import tiny_tiger


def tree():
    return EligibleTrie(torch.tensor([[1, 3], [1, 4], [2, 3], [2, 4]]), "cpu")


def test_blocked_sid_never_aliases_first_sibling():
    trie = tree()
    history = torch.tensor([[2]])
    logits = torch.zeros(1, 2, 2, 5)
    items = torch.tensor([[1, 2]])
    with pytest.raises(ValueError, match="row=0.*item=2.*depth=1"):
        trie.transitions(logits, items, history, torch.tensor([[.5, 0., .1, .4]]))
    scores = trie.transitions(logits, items, history, strict=False)[0].sum(-1)
    assert scores.exp().tolist() == [[.5, 0.]]
    empty = trie.transitions(logits, items, torch.tensor([[1, 2, 3, 4]]), strict=False)[0]
    assert empty.sum(-1).isneginf().all()


@pytest.mark.parametrize("method", ["tb", "db", "prefix_ce", "subtb"])
def test_known_normalizer_exact_policy(method):
    # Eligible masses are 5,1,4. The path to item 3 has factors .5 and .2.
    logits = torch.zeros(1, 3, 2, 5, dtype=torch.double)
    logits[:, 1:, 1, 4] = math.log(4)
    logits.requires_grad_()
    q = torch.tensor([[.5, 0., .1, .4]], dtype=torch.double, requires_grad=True)
    loss = curriculum.path_loss(tree(), logits, torch.tensor([[1, 3, 4]]),
                                torch.tensor([[2]]), q, method)
    if method != "prefix_ce":
        assert loss.item() < 1e-20
    loss.backward()
    assert logits.grad.abs().max().item() < 1e-12
    assert q.grad is None


def test_tb_compares_whole_path_and_uses_unsampled_mass():
    # Uniform policy gives item 4 probability .25. Its teacher mass is .1.
    loss = curriculum.path_loss(tree(), torch.zeros(1, 1, 2, 5), torch.tensor([[4]]),
                                torch.tensor([[0]]), torch.tensor([[.2, .4, .3, .1]]), "tb")
    assert loss.item() == pytest.approx(math.log(2.5)**2)
    with pytest.raises(ValueError, match="mass"):
        curriculum.path_loss(tree(), torch.zeros(1, 1, 2, 5), torch.tensor([[4]]),
                             torch.tensor([[0]]), torch.tensor([[.2, .4, .4, 0.]]), "tb")


def test_beam_returns_requested_prefix_of_wider_search():
    inputs, model, batch = tiny_tiger()
    trie = EligibleTrie(inputs.tokens, "cpu")
    full, scores = decode(model, batch, trie, decoder="beam", k=50)
    ids, values = decode(model, batch, trie, decoder="beam", num_beams=50, num_return_sequences=10)
    assert torch.equal(full[:, :10], ids)
    torch.testing.assert_close(scores[:, :10], values)
    with pytest.raises(ValueError):
        decode(model, batch, trie, decoder="beam", num_beams=5, num_return_sequences=10)


def test_select_constrained_hv_and_no_feasible():
    history = [dict(epoch=i, beam_hv=hv, beam_tail_ndcg=tail, accuracy_ratio=r)
               for i, (hv, tail, r) in enumerate([(9, 1, .90), (7, 1, .95), (7, 2, .96), (7, 2, .97)], 1)]
    assert fit.select_epoch(history, floor=.95)["epoch"] == 3
    assert fit.select_epoch(history, floor=.98) is None
    assert fit.select_epoch(history, floor=None)["epoch"] == 1
    assert fit.stopping([dict(history[0], epoch=i, beam_hv=i) for i in range(1,16)], 0, floor=.95)


@pytest.mark.parametrize("loss", ["prefix_ce", "db", "tb", "subtb"])
def test_one_queue_per_loss(loss):
    args = fit.parse_args(["--output=.", "--root=.", "--loss", loss, "--accuracy-floor=.95"])
    fit.check_options(args)
    assert fit.classic_cells(loss) == [("F1", loss)]
    assert fit.sequential_front.STUDIES[loss] == [("ray", loss), ("integrated", loss), ("F1", loss)]
    with pytest.raises(ValueError):
        fit.check_options(fit.parse_args(["--output=.", "--root=.", "--loss", loss, "--accuracy-floor=.95",
                                          "--num-beams=10", "--num-return-sequences=20"]))


def test_fixed_grid_hv_requires_five_distinct_matching_points():
    rows = [dict(seed=42, method="tb", fixed_omega=w, ndcg10=x, novelty10=y, run=str(i),
                 input_manifest_sha256="b", sampler="sasrec_curriculum", reward="F1", tau=8,
                 num_beams=20, num_return_sequences=10, exclude_seen_items=True,
                 beam_normalization="eligible_children", checkpoint_sha256=str(i), accuracy_floor=.95)
            for i,(w,x,y) in enumerate([(0,.1,.9),(.25,.2,.7),(.5,.2,.6),(.75,.3,.5),(1,.4,.4)])]
    assert pareto_test.fixed_fronts(rows)[0]["grid_hv"] == pytest.approx(.25)
    for invalid in [rows[:-1], rows+[rows[0]], rows[:-1]+[dict(rows[-1], num_beams=10)]]:
        with pytest.raises(ValueError):
            pareto_test.fixed_fronts(invalid)


def test_sft_ratio_uses_relevance_endpoint_and_fixed_only_at_one():
    pts = [dict(omega=w, ndcg=v) for w,v in zip(fit.GRID, [.03,.04,.05,.06,.09])]
    assert fit.relative_accuracy(dict(points=pts), .1)[-1] == pytest.approx(.9)
    assert fit.floor_for_weight(.95, 0.) is None
    assert fit.floor_for_weight(.95, 1.) == fit.floor_for_weight(.95, None) == .95
    with pytest.raises(ValueError):
        fit.relative_accuracy(dict(points=pts[:-1]), .1)


@pytest.mark.parametrize("injection", [None, "output_concat", "decoder_film", "output_film", "decoder_additive"])
def test_test_export_uses_validation_decoder(injection):
    inputs, base, batch = tiny_tiger()
    trie = EligibleTrie(inputs.tokens, "cpu")
    model = base
    opts = dict(decoder="beam", num_beams=20, k=10)
    if injection:
        model = fit.RTConditionalTiger(base, injection=injection).eval()
        with torch.no_grad():
            model.conditioner[-1].weight.normal_(std=.05)
        batch = dict(batch, omega=.75)
        with model.decoder_condition(.75):
            expected = decode(model, batch, trie, **opts)[0]
    else:
        expected = decode(model, batch, trie, **opts)[0]
    info = dict(decoder="eligible_trie", num_beams=20, num_return_sequences=10,
                selection_grid=list(fit.GRID) if injection else [None])
    result = pareto_test.generate_top(model, batch, trie, inputs.tokens, info)
    assert torch.equal(result, inputs.tokens[expected - 1])


def test_fixed_queue_validates_before_test_and_rejects_changed_ratio(tmp_path):
    import json
    from pathlib import Path
    from flowrec.evaluation.topk_recommendations import sha256_file

    root = Path(fit.__file__).resolve().parents[2]
    folder = tmp_path / "fixed"
    (folder/"initial").mkdir(parents=True)
    spec = dict(split="validation", users=22363, num_beams=10, num_return_sequences=10, history_policy="exclude_observed_history",
                input_manifest_sha256="hash", beam_normalization="eligible_children", omega=None)
    (folder/"initial"/"validation-0.json").write_text(json.dumps(dict(spec, checkpoint="SFT-hash", ndcg=.1)))
    files = ("scripts/beauty_conditional/inputs.py", "scripts/mor_amazon/inputs.py",
             "scripts/beauty_conditional/pareto_test.py", "scripts/beauty_conditional/evaluate.py",
             "flowrec/models/tiger.py", "flowrec/models/sid_beam.py")
    cfg = dict(loss="tb", accuracy_floor=.95, conditional=False, monitor=fit.MONITOR,
               selection_rule=fit.CONSTRAINED_RULE, sampler="sasrec_curriculum", curriculum_steps=650,
               group_size=4, include_positive=True, replacement=False, fixed_omega=1., omega_train=1.,
               omega_validation=[None], architecture={"fixed_omega": 1.}, tau=8, reward="(S^w V^(1-w))^8",
               cells=[["F1","tb"]], dataset="beauty", backbone="tiger", seeds=[42,43,44], smoke=False,
               input_manifest="hash", normalization="eligible_children", beam_width=10, num_return_sequences=10,
               test_beam_width=20, test_num_return_sequences=20,
               generation_exclude_seen_items=True, exclude_history=True, improvement=0, batch_size=2048,
               train_rows=131413, validation_rows=22363, source={f:sha256_file(root/f) for f in files})
    config = folder/"config.json"
    config.write_text(json.dumps(cfg))
    for seed in cfg["seeds"]:
        run = folder / f"seed-{seed}" / "F1_tb"
        run.mkdir(parents=True)
        meta = dict(config=sha256_file(config), seed=seed, reward="F1", method="tb", architecture=cfg["architecture"])
        accuracy = .1 if seed==42 else .01
        if seed==42:
            (run/"best.pt").write_bytes(b"selected")
        ratio = accuracy/.1
        val = dict(spec, checkpoint=sha256_file(run/"best.pt") if seed==42 else "na",
                   beam_hv=accuracy*.5, ndcg5=.05, ndcg=accuracy, novelty=.5)
        epoch = dict(epoch=1, accuracy_ratio=ratio, ratios_to_sft=[ratio], beam_hv=val["beam_hv"],
                     beam_tail_ndcg=.01, validation=val)
        (run/"history.json").write_text(json.dumps([epoch]))
        (run/"result.json").write_text(json.dumps(dict(meta=meta, epochs=1, lambda_aux=.1,
            best=epoch if seed==42 else None, status="done" if seed==42 else "no_feasible_checkpoint")))
    [selected] = pareto_test.planned_runs(tmp_path,"hash","fixed")
    assert selected[2]["num_beams"] == selected[2]["num_return_sequences"] == 20
    assert selected[2]["seed"]==42 and selected[2]["method"]=="tb"
    (run/"history.json").write_text(json.dumps([dict(epoch, accuracy_ratio=1.)]))
    with pytest.raises(ValueError,match="ratios"):
        list(pareto_test.planned_runs(tmp_path,"hash","fixed"))


def test_each_launcher_matches_36_planned_cells(tmp_path):
    from scripts.beauty_conditional.queue_args import commands

    expected_arms = ("fixed_0", "fixed_0.25", "fixed_0.5", "fixed_0.75", "fixed_1",
                     "output_concat", "decoder_additive", "decoder_film", "output_film",
                     "classic", "ray", "integrated")
    expected = [(arm, seed) for arm in expected_arms for seed in (42, 43, 44)]
    for loss in ["prefix_ce", "db", "tb", "subtb"]:
        cases = []
        for cmd in commands(loss, .95, 10, 10, inputs=tmp_path, output=tmp_path / "out"):
            args = fit.parse_args(cmd)
            fit.check_options(args)
            assert args.loss == loss and args.num_beams == args.num_return_sequences == 10
            assert args.accuracy_floor == .95 and not args.historical_beam
            if args.sequential_study:
                arms = ["classic" if reward == "F1" else reward
                        for reward, method in fit.sequential_front.STUDIES[loss] if method == loss]
            elif args.fixed_omega is not None:
                arms = [f"fixed_{args.fixed_omega:g}"]
            else:
                arms = [args.injection]
            cases.extend((arm,seed) for arm in arms for seed in fit.SEEDS)
        assert sorted(cases)==sorted(expected) and len(cases)==36


def test_twenty_returns_leave_selection_metrics_at_ten(tmp_path):
    inputs, base, batch = tiny_tiger()
    model = fit.RTConditionalTiger(base, injection="output_concat").eval()
    common = dict(inputs=inputs, model=model, loader=[batch], split="validation",
                  checkpoint="fixture", output_dir=tmp_path, omegas=[1.], decoders=("beam",),
                  num_beams=20, metrics_only=True)
    [ten] = fit.evaluate_grid(**common, run="ten")
    [twenty] = fit.evaluate_grid(**common, run="twenty", num_return_sequences=20)
    assert twenty["num_return_sequences"] == 20
    assert twenty["ndcg"] == ten["ndcg"] and twenty["novelty"] == ten["novelty"]
    assert twenty["ndcg20"] >= ten["ndcg"] and twenty["hr20"] >= twenty["hr10"]
