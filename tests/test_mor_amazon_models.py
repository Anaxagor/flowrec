import pytest
import torch

from flowrec.models.gpt2 import GPT2RecModel
from scripts.beauty_conditional.train import EligibleTrie, unique_history
from scripts.mor_amazon.models import (
    candidate_logits, condition, decode, encode, make_student, policy_sample, valid_logp,
)


def gpt_fixture():
    torch.manual_seed(23)
    torch.set_num_threads(1)
    mapping = {str(n).zfill(3): [1 + n // 9, 6 + n % 3, 10 + n // 3 % 3, 15] for n in range(36)}
    ref = GPT2RecModel(codebook_size=16, sem_id_len=4, semantic_id_mapping=mapping,
                       num_layers=2, embedding_dim=16, dim_feedforward=32, num_heads=2,
                       dropout=.2, max_position_embeddings=16).eval().requires_grad_(False)
    hist = torch.tensor([[0, 1, 1], [3, 4, 5]])
    mask = hist.ne(0)
    batch = dict(user_ids=torch.arange(2), history_item_ids=hist, history_mask=mask,
                 history_token_ids=ref.item_semantic_ids[(hist-1).clamp_min(0)],
                 history_token_mask=mask.unsqueeze(-1).expand(-1, -1, 4))
    return ref, batch, EligibleTrie(ref.item_semantic_ids, "cpu")


def full_sequence(base, batch, ids):
    b, k, depth = ids.shape
    expanded = {key: value.repeat_interleave(k, 0) for key, value in batch.items()}
    expanded["target_token_ids"] = ids.reshape(-1, depth)
    expanded["target_token_mask"] = torch.ones_like(expanded["target_token_ids"], dtype=torch.bool)
    return base._forward_prefix_target(expanded).logits.reshape(b, k, depth, -1)


@pytest.mark.parametrize("omega", [0., .5, 1.])
def test_gpt_zero_init_and_unconditioned_fixed_students(omega):
    ref, batch, trie = gpt_fixture()
    student = make_student(ref)
    ids, lp = decode(ref, batch, trie, decoder="beam")
    with condition(student, omega):
        torch.testing.assert_close(candidate_logits(student, encode(student, batch), trie.tokens[ids]),
                                   full_sequence(ref, batch, trie.tokens[ids]), atol=1e-6, rtol=0)
        actual, scores = decode(student, batch, trie, decoder="beam")
        assert torch.equal(actual, ids)
        torch.testing.assert_close(scores, lp, atol=1e-6, rtol=0)
    fixed = make_student(ref, conditioned=False)
    assert not fixed.training and all(p.requires_grad for p in fixed.parameters())
    assert all(p.requires_grad for p in student.parameters())
    assert all(not p.requires_grad for p in ref.parameters())


def test_nonzero_per_user_condition_beam_cache_scores_sampling_and_gradients():
    ref, batch, trie = gpt_fixture()
    student = make_student(ref)
    with torch.no_grad():
        student.conditioner[-1].weight.normal_(std=.03)
        student.model.lm_head.up.weight.normal_(std=.03)
    history = unique_history(batch)
    with condition(student, torch.tensor([.15, .95])):
        state = encode(student, batch)
        items, lp = decode(student, batch, trie, decoder="beam")
        scores = valid_logp(student, state, trie, history, items)
        full = full_sequence(student.base, batch, trie.tokens[items])
        expected = trie.transitions(full, items, history)[0].sum(-1)
        torch.testing.assert_close(lp, expected, atol=1e-5, rtol=0.)
        torch.testing.assert_close(scores, expected, atol=1e-5, rtol=0.)
        for drawn in (policy_sample(student, state, trie, history, 8),
                      decode(student, batch, trie, decoder="sample")[0]):
            assert not (drawn[:, :, None] == history[:, None, :]).any()
        assert all(len(torch.unique(row)) == 10 for row in drawn)
        params = tuple(student.parameters())
        grads = torch.autograd.grad(scores.sum(), params, retain_graph=True)
        dense_grads = torch.autograd.grad(expected.sum(), params)
        for actual, want in zip(grads, dense_grads):
            torch.testing.assert_close(actual, want, atol=2e-5, rtol=1e-4)
        assert not any(p.grad is not None for p in ref.parameters())


def test_normalized_beam_matches_native_when_history_allowed():
    ref, batch, trie = gpt_fixture()
    ids, scores = decode(ref, batch, trie, decoder="beam", k=20, normalized=True, exclude_history=False)
    native = ref.generate(batch, num_beams=20, num_return_sequences=20)
    assert torch.equal(trie.tokens[ids], native)
    assert torch.isfinite(scores).all()


def test_position_capacity_enforced_before_prompt_forward():
    ref, batch, _ = gpt_fixture()
    ref.config.n_positions = 15
    with pytest.raises(ValueError, match="capacity"):
        encode(ref, batch)


def test_real_step_profiler_exercises_all_five_tiger_objectives():
    from flowrec.models.sasrec import SASRec, SASRecConfig
    from scripts.mor_amazon.preflight import _audit_steps
    from test_beauty_conditional_evaluation import tiny_tiger

    inputs, inputs_model, batch = tiny_tiger()
    inputs.model = inputs_model.eval().requires_grad_(False)
    inputs.teacher = SASRec(SASRecConfig(item_vocab_size=121, d_model=12, nhead=2,
                                         num_layers=1)).eval().requires_grad_(False)
    report = _audit_steps(inputs, batch, EligibleTrie(inputs.tokens, "cpu"), "tiger")
    assert len(report["methods"]) == 5 and report["full_catalog_allocations"] == 0
    assert all(row["audited_operations"] > 0 for row in report["methods"].values())


@pytest.mark.parametrize("kind", ["gpt2", "tiger"])
def test_full_trie_oracle_matches_every_eligible_leaf(kind):
    from scripts.mor_amazon.models import exhaustive_logp
    from test_beauty_conditional_evaluation import tiny_tiger
    if kind == "gpt2":
        ref, batch, trie = gpt_fixture()
    else:
        inputs, ref, batch = tiny_tiger()
        trie = EligibleTrie(inputs.tokens, "cpu")
    with torch.inference_mode():
        scores = exhaustive_logp(ref, batch, trie, chunk=3)
        ids = torch.arange(1, trie.n + 1).expand(len(batch["user_ids"]), -1)
        expected = valid_logp(ref, encode(ref, batch), trie, unique_history(batch), ids)
        torch.testing.assert_close(scores, expected.double(), atol=1e-5, rtol=0.)
        torch.testing.assert_close(scores.logsumexp(1), torch.zeros(len(ids), dtype=torch.double),
                                   atol=1e-6, rtol=0.)


def test_archive_reproduction_resume_retains_exact_ranks_and_counts(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from scripts.mor_amazon import preflight
    ref, batch, trie = gpt_fixture()
    batch["target_item_ids"] = torch.tensor([2, 8])
    pop = torch.arange(trie.n + 1)
    legacy_items = decode(ref, batch, trie, decoder="beam", k=20, normalized=True, exclude_history=False)[0]
    totals = preflight._RankingTotals([5, 10, 20])
    totals.observe(batch["target_item_ids"], legacy_items, pop)
    expected = totals.metrics(trie.n)
    dm = SimpleNamespace(val_dataset=[0, 1], test_dataset=[0, 1],
                         _eval_dataloader=lambda ds, batch_size: [batch])
    inputs = SimpleNamespace(dm=dm, model=ref, manifest_sha256="fixture")
    monkeypatch.setattr(preflight, "archive_protocol", lambda *_: ([5, 10, 20], 20,
                                                                  dict(validation=expected, test=expected)))
    monkeypatch.setattr(preflight, "training_item_popularity", lambda _: pop)
    first = preflight._reproduce(inputs, trie, "gpt2", tmp_path, 2, tmp_path)
    assert all(max(v["absolute_errors"].values()) == 0 for v in first.values())
    def fail_repeated_inference(*args, **kwargs):
        pytest.fail("A completed split should not be inferred again")
    monkeypatch.setattr(preflight, "decode", fail_repeated_inference)
    assert first == preflight._reproduce(inputs, trie, "gpt2", tmp_path, 2, tmp_path)


def test_native_fallback_retains_eligible_and_uses_its_own_receipt(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from scripts.mor_amazon import preflight
    ref, batch, trie = gpt_fixture()
    pop = torch.arange(trie.n + 1)
    target = torch.tensor([2, 8])
    batch["target_item_ids"] = target
    ids, _ = decode(ref, batch, trie, decoder="beam", k=20, normalized=True, exclude_history=False)
    totals = preflight._RankingTotals([5, 10, 20])
    totals.observe(target, ids, pop)
    expected = totals.metrics(trie.n)
    import copy, json
    rawids = [str(n).zfill(3) for n in range(36)]
    seen_batch_sizes = []
    def loader(dataset, batch_size):
        seen_batch_sizes.append(batch_size)
        return [batch]
    dm = SimpleNamespace(semantic_ids=dict(zip(rawids, trie.tokens[1:].tolist())),
                         item2id=dict(zip(rawids, range(1,37))), num_items=36,
                         val_dataset=[0,1], test_dataset=[0,1], _eval_dataloader=loader)
    inputs = SimpleNamespace(dm=dm, model=ref, manifest_sha256="fixture")
    settings = dict(cli_args=dict(test_batch_size=64))
    (tmp_path/"resolved_config.json").write_text(json.dumps(settings))
    monkeypatch.setattr(preflight, "training_item_popularity", lambda _: pop)
    bad = dict(expected)
    bad["ARP@10"] += .25
    def row(scores):
        return dict(expected=expected, observed=scores, absolute_errors=preflight._archive_errors(expected,scores),
                    normalized_eligible_beam10={"num_examples":2, "NDCG@10":.9})
    prior = dict(dataset="fixture", reproduction=dict(validation=row(bad),test=row(expected)))
    (tmp_path/"preflight_failed.json").write_text(json.dumps(prior))
    result = preflight._fallback(inputs,"gpt2",tmp_path,tmp_path,copy.deepcopy(prior))
    assert seen_batch_sizes == [64] and result["passed"]
    assert result["reproduction"]["validation"]["integer_counts"]["ARP@10"]["numerator_delta"] == 0
    assert result["reproduction"]["validation"]["normalized_eligible_beam10"]["NDCG@10"] == .9
    assert result["reproduction"]["validation"]["optimized_observed"] == bad
    assert (tmp_path/"preflight_native_validation.json").is_file()
    assert not (tmp_path/"preflight_native_test.json").exists()
    assert preflight._fallback(inputs,"gpt2",tmp_path,tmp_path,copy.deepcopy(prior)) == result
    assert seen_batch_sizes == [64]
    wrong = copy.deepcopy(prior)
    wrong["reproduction"]["validation"]["expected"] = dict(expected, **{"ARP@10": expected["ARP@10"]+.75})
    (tmp_path/"preflight_failed.json").write_text(json.dumps(wrong))
    with pytest.raises(ValueError,match="still differs"):
        preflight._fallback(inputs,"gpt2",tmp_path,tmp_path,wrong)
    assert seen_batch_sizes == [64,64] and (tmp_path/"preflight_native_failed.json").is_file()


def test_cache_oracle_rejects_production_score_perturbations():
    from scripts.mor_amazon.preflight import _cache_errors
    target = torch.tensor([[-4.6, -2.3]], dtype=torch.float64)
    score = target.float()
    inaccurate_dense32 = score + 1.5e-5
    info = _cache_errors(score, score, inaccurate_dense32, target)
    assert info["max_cache_vs_full_beam_error"] < 1e-6
    assert info["max_cache_vs_full_fp32_beam_error"] > 1e-5
    for beam, candidate in ((score + 1.5e-5, score), (score, score + 1.5e-5)):
        with pytest.raises(AssertionError, match="dense FP64"):
            _cache_errors(beam, candidate, inaccurate_dense32, target)


def test_independent_dense_fp64_oracle_keeps_nonzero_per_user_condition():
    import copy
    from scripts.mor_amazon.preflight import _full_gpt_logp
    ref, batch, trie = gpt_fixture()
    student = make_student(ref)
    with torch.no_grad():
        student.conditioner[-1].weight.normal_(std=.03)
        student.model.lm_head.up.weight.normal_(std=.03)
        oracle = copy.deepcopy(student).double().eval().requires_grad_(False)
        oracle.model.set_attn_implementation("eager")
        omega = torch.tensor([0., .85])
        with condition(student, omega):
            ids, scores = decode(student, batch, trie, decoder="beam")
        with condition(oracle, omega):
            dense = _full_gpt_logp(oracle.base, batch, trie, unique_history(batch), ids)
        assert dense.dtype == torch.float64 and scores.dtype == torch.float32
        torch.testing.assert_close(scores.double(), dense, atol=1e-5, rtol=0.)
        with condition(oracle, omega.flip(0)):
            mismatched = _full_gpt_logp(oracle.base, batch, trie, unique_history(batch), ids)
        assert not torch.allclose(scores.double(), mismatched, atol=1e-5, rtol=0.)


def test_gpt_beam_rejects_disabled_normalization():
    ref, batch, trie = gpt_fixture()
    with pytest.raises(ValueError, match="eligible_children"):
        decode(ref, batch, trie, decoder="beam", normalized=False)
    with pytest.raises(ValueError, match="valid semantic-ID"):
        ref.generate(batch, num_beams=20, constrain_valid_sequences=False)
