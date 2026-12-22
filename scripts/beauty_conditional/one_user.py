"""Fixed-preference Beauty diagnostic on train row 4, with a shared curriculum."""
import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from flowrec.data.indexed_batches import create_indexed_parts
from scripts.beauty_conditional.inputs import load_inputs, read_json
from scripts.beauty_conditional.rt_model import RTConditionalTiger
from scripts.beauty_conditional.train import (EligibleTrie, _move, dense_target,
    teacher_scores, unique_history, weighted_sft, log_components, log_utility)


@torch.no_grad()
def path_log_flows(trie, reward):
    """Log sum of eligible leaf rewards on each item's root-to-leaf path (IDs start at 1)."""
    reward = reward.reshape(-1).double()
    if reward.numel() != trie.n or not torch.isfinite(reward).all() or (reward < 0).any() or reward.sum() <= 0:
        raise ValueError("Invalid eligible catalog rewards")
    levels = [reward.sum().expand_as(reward)]
    for path, sizes in zip(trie.paths, trie.sizes):
        groups = path[1:]
        masses = reward.new_zeros(sizes.numel()).scatter_add_(0, groups, reward)
        levels.append(masses[groups])
    torch.testing.assert_close(levels[-1], reward, rtol=0, atol=0)
    return torch.stack(levels, dim=-1).log()


def norm(loss, params):
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    return torch.stack([g.detach().double().norm() for g in grads if g is not None]).norm().item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=int, required=True, choices=range(15))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--sft-weight", type=float, choices=(0., 1.), default=1.)
    parser.add_argument("--reference-config", type=Path)
    sampling = parser.add_mutually_exclusive_group()
    sampling.add_argument("--vast-eight", action="store_true")
    sampling.add_argument("--uniform-negatives", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--flow-losses", action="store_true", help="Run DB, SubTB and raw Q-MSE instead of TB, item CE and prefix CE")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    methods = ("db", "subtb", "q_mse") if args.flow_losses else ("tb", "item_ce", "prefix_ce")
    method = methods[args.task // 5]
    w = (args.task % 5) / 4
    torch.manual_seed(42)
    inputs = load_inputs(read_json(Path("inputs.json")))
    _, collate = create_indexed_parts(inputs.dm, None)
    batch = _move(collate([4]), args.device)
    omega = torch.tensor([w], device=args.device)
    model = RTConditionalTiger(inputs.model).to(args.device).eval()
    trie = EligibleTrie(inputs.tokens, args.device)
    hist = unique_history(batch)
    gold = batch["target_item_ids"].reshape(1, 1)
    assert not (hist == gold).any() and torch.equal(trie.tokens[gold[:, 0]], batch["target_token_ids"])
    with torch.no_grad():
        scores = teacher_scores(inputs.teacher.to(args.device), batch)
        q = dense_target(scores, inputs.novelty[1:].to(args.device), hist, omega, "F1")
        if args.flow_losses:
            from flowrec.ft_methods.gflow.losses.detailed_balance import detailed_balance_loss
            from flowrec.ft_methods.gflow.losses.subtrajectory_balance import subtrajectory_balance_loss
            from flowrec.ft_methods.gflow.losses.q_distill import q_distill_loss

            rel, nov = log_components(scores, inputs.novelty[1:].to(args.device)[None])
            reward = log_utility(rel, nov, omega, "F1").exp().masked_fill(q == 0, 0)
            log_flows = path_log_flows(trie, reward)
            torch.testing.assert_close(reward / reward.sum(), q, rtol=1e-10, atol=0)
    eligible = q[0].gt(0).nonzero().flatten() + 1
    allowed_neg = q.gt(0).scatter(1, gold - 1, False)
    uniform_proposal = allowed_neg.double() / allowed_neg.sum() if args.uniform_negatives else None
    params = list(model.parameters())
    optimizer = torch.optim.AdamW(params, lr=1e-5, weight_decay=0)
    rng = torch.Generator(device=args.device)

    if args.vast_eight:
        from scripts.beauty_conditional.evaluate import decode
        with torch.no_grad():
            ids, beam_lp = decode(inputs.model.to(args.device).eval(), batch, trie,
                                  decoder="beam", k=100, normalized=True)
            novelty = inputs.novelty.to(args.device)[ids].double().clamp_min(.05)
            joint = ids.gather(1, (beam_lp.double() + 8 * novelty.log()).argmax(1, keepdim=True))
            anchors = torch.cat((joint, ids[:, :1], gold), dim=1)
            if anchors.tolist() != [[6166, 790, 9]]:
                raise ValueError(f"Different anchors from archived Vast Beauty row 4: {anchors}")

    def components(step):
        with model.decoder_condition(omega):
            if args.vast_eight:
                encoded = model.base.cache_history_encoding(batch)
                with torch.no_grad():
                    draws = trie.policy_sample(model.base, encoded, hist, 4)
                    items = torch.cat((draws, anchors, trie.uniform_sample(hist, 1)), dim=1)
                rows = items - 1
                gold_slot = 6
                scoring_batch = encoded
            else:
                proposal = uniform_proposal
                if proposal is None:
                    alpha = -1 + 2 * min(step / 320, 1)
                    proposal = (alpha * scores.double()).masked_fill(~allowed_neg, -torch.inf).softmax(1)
                neg = torch.multinomial(proposal, 3, replacement=False, generator=rng)
                rows = torch.cat((gold - 1, neg), dim=1)
                items = rows + 1
                gold_slot = 0
                scoring_batch = batch
            logits = model.base.candidate_token_logits(scoring_batch, candidate_token_ids=trie.tokens[items])
        sft = weighted_sft(logits[:, gold_slot], batch["target_token_ids"], batch["target_token_mask"],
                           torch.ones_like(omega))
        lp, _, branch_ce = trie.transitions(logits, items, hist, q if method == "prefix_ce" else None)
        leaf = lp.sum(-1)
        if method == "db":
            flows = log_flows[rows]
            aux, _ = detailed_balance_loss(lp.double(), flows[..., :-1], flows[..., 1:], reward.gather(1, rows))
        elif method == "subtb":
            aux, _ = subtrajectory_balance_loss(lp.double(), log_flows[rows], reward.gather(1, rows), subtb_lambda=1.)
        elif method == "q_mse":
            raw = logits.gather(-1, trie.tokens[items].unsqueeze(-1)).squeeze(-1)
            aux, _ = q_distill_loss(raw, log_flows[rows], torch.ones_like(raw, dtype=torch.bool))
        elif method == "tb":
            aux = (leaf - q.gather(1, rows).log()).square().mean()
        elif method == "prefix_ce":
            aux = branch_ce.mean()
        elif args.vast_eight:
            # Balance-heuristic importance sampling for the same full-catalog CE.
            # Count every overlapping anchor, and keep repeated slots in the mean.
            atoms = (items[:, :, None] == anchors[:, None]).sum(-1)
            mixture = (4 * leaf.detach().double().exp() + atoms + 1. / eligible.numel()) / 8
            aux = -(q.gather(1, rows) / mixture * leaf).mean()
        else:
            # Sequential sampling without replacement. At draw j, sum the
            # already known contributions and importance-estimate the rest.
            terms = -q.gather(1, rows) * leaf
            mass = proposal.gather(1, neg)
            remaining = 1 - torch.nn.functional.pad(mass.cumsum(1)[:, :-1], (1, 0))
            aux = (terms.cumsum(1)[:, :-1] + terms[:, 1:] * remaining / mass).mean()
        return sft, aux

    @torch.no_grad()
    def measure(step):
        with model.decoder_condition(omega):
            return measure_conditioned(step)

    def measure_conditioned(step):
        encoded = model.base.cache_history_encoding(batch)
        pieces = []
        for items in eligible.split(256):
            items = items[None]
            logits = model.base.candidate_token_logits(encoded, candidate_token_ids=trie.tokens[items])
            lp, _, _ = trie.transitions(logits, items, hist)
            pieces.append(lp.sum(-1).double())
        lp = torch.cat(pieces, 1)
        target = q[:, eligible - 1]
        assert abs(lp.exp().sum().item() - 1) < 1e-4
        row = dict(step=step, kl=(target * (target.log() - lp)).sum().item(),
                   tv=(target - lp.exp()).abs().sum().item()/2, seconds=time.monotonic()-start)
        with (args.out / "trace.jsonl").open("a") as f:
            print(json.dumps(row, allow_nan=False), file=f)
        return lp.cpu()

    start = time.monotonic()
    if args.reference_config:
        ref = read_json(args.reference_config)
        expected = dict(method=method, omega=w, manifest=inputs.manifest_sha256,
                        example_index=4, seed=42, target=gold.item(), tau=8, rho=.25)
        if any(ref[k] != v for k, v in expected.items()):
            raise ValueError("Reference calibration does not match this run")
        ratios, weight = ref["ratios"], ref["lambda_aux"]
    else:
        rng.manual_seed(1234)
        ratios = []
        for _ in range(5):
            sft, aux = components(0)
            ratios.append(norm(aux, params)/norm(sft, params))
        weight = .25/statistics.median(ratios)
    metadata = dict(smoke=args.smoke, sft_weight=args.sft_weight, reference_config=str(args.reference_config) if args.reference_config else None, method=method, omega=w, lambda_aux=weight, ratios=ratios, rho=.25,
                    manifest=inputs.manifest_sha256, example_index=4, user=int(batch["user_ids"].item()),
                    target=gold.item(), seed=42, steps=args.steps, tau=8, curriculum_steps=None if args.vast_eight or args.uniform_negatives else 320,
                    sampler="vast_m1_eight" if args.vast_eight else ("uniform_negatives" if args.uniform_negatives else "sasrec_curriculum"),
                    anchors=anchors.tolist() if args.vast_eight else None)
    if args.flow_losses:
        metadata.update(flow_basis="unnormalized eligible F1 reward", root_log_flow=log_flows[0, 0].item())
        if method == "subtb":
            metadata["subtb_lambda"] = 1.0
    (args.out / "config.json").write_text(json.dumps(metadata, indent=2, allow_nan=False))
    rng.manual_seed(42)
    measure(0)
    for step in range(1, args.steps+1):
        optimizer.zero_grad(set_to_none=True)
        sft, aux = components(step-1)
        loss = weight * aux
        if args.sft_weight:
            loss = loss + args.sft_weight * sft
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        optimizer.step()
        if step % 200 == 0 or step == args.steps:
            lp = measure(step)
    torch.save(dict(item_ids=eligible.cpu(), target=q[:, eligible-1].cpu(), log_p=lp),
               args.out / "distribution.pt")
    torch.save(model.state_dict(), args.out / "final.pt")
    (args.out / "summary.json").write_text(json.dumps(dict(metadata, completed_steps=step,
                                                  seconds=time.monotonic()-start), allow_nan=False))


if __name__ == "__main__":
    main()
