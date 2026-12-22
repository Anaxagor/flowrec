"""Paired CPU validation diagnostic for full-vocabulary and eligible-child Beam-10 scoring."""
import argparse
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from flowrec.evaluation.topk_recommendations import sha256_file
from scripts.beauty_conditional.evaluate import decode
from scripts.beauty_conditional.inputs import ROOT, load_inputs
from scripts.beauty_conditional.rt_model import RTConditionalTiger
from scripts.beauty_conditional.rt_report import check, read
from scripts.beauty_conditional.train import EligibleTrie, unique_history


def ndcg(items, targets):
    return ((items == targets[:, None]) / torch.arange(2, 12).double().log2()).sum(1)


def describe(output, summary, audit):
    lines = ["# Paired Beam-10 decoding diagnostic", "",
        f"Both scoring rules decoded the same {audit['users']} validation histories on CPU with the same "
        "weights. At each SID prefix, the old rule applies log-softmax across the complete token "
        "vocabulary and then masks ineligible edges. The new rule masks first and normalizes over "
        "the eligible children. Both beams exclude history items.", "",
        "| Prior checkpoint | ω | Shared items out of 10 | Same top 1 | Old NDCG@10 | New NDCG@10 |",
        "|---|---:|---:|---:|---:|---:|"]
    for row in summary.itertuples():
        w = "—" if pd.isna(row.omega) else f"{row.omega:g}"
        lines.append(f"| {row.run} | {w} | {row.mean_overlap_items:.2f} | {row.same_top1_fraction:.1%} | "
                     f"{row.old_ndcg:.5f} | {row.eligible_ndcg:.5f} |")
    lines += ["", f"All {audit['compared_rank_scores']:,} returned item scores were checked against "
        f"independent teacher-forced scores. The maximum absolute error was "
        f"{audit['max_teacher_forced_score_error']:.3g}. The old decoder’s mean rank agreement "
        f"with the archived validation lists was {summary.archived_old_rank_agreement.mean():.1%}. "
        "All ten recommendations in each list were distinct and eligible.", "",
        "These measurements describe decoder sensitivity for fixed checkpoints on a validation "
        "subset. Training-target and proposal changes between pilots require separate comparisons.", "",
        "[Per-user paired outcomes](paired_users.parquet) · [Ranks and both item log probabilities]"
        "(rank_scores.parquet) · [Selection and provenance](audit.json)", ""]
    (output/"diagnostic.md").write_text("\n".join(lines))


@torch.inference_mode()
def diagnose(config, prior, frozen_results, output, users=128, seed=42):
    output.mkdir(parents=True, exist_ok=True)
    inputs = load_inputs(config)
    reference = inputs.dm.val_dataset
    selected = np.sort(np.random.default_rng(seed).choice(len(reference), users, replace=False))
    ds, collate = inputs.dm._loader_parts(reference, inputs.dm._make_collator())
    loader = DataLoader(Subset(ds, selected.tolist()), collate_fn=collate, shuffle=False, batch_size=16)
    trie = EligibleTrie(inputs.tokens, "cpu")
    scores, pairs, archive_paths = [], [], {}
    for run in ("frozen", "rt_vargrad", "rt_grpo"):
        if run == "frozen":
            model = inputs.model.eval()
            digest = sha256_file(ROOT / config["paths"]["tiger_checkpoint"])
            old_dir = frozen_results / "frozen/validation"
            omegas = (None,)
        else:
            directory = prior / "training" / run
            receipt = read(directory / "result.json")
            digest = sha256_file(directory / "best.pt")
            check(digest == receipt["checkpoint_sha256"], f"Wrong prior checkpoint for {run}")
            old_dir = directory / f"step-{receipt['best_step']}" / run / "validation"
            model = RTConditionalTiger(inputs.model).eval()
            model.load_state_dict(torch.load(directory / "best.pt", map_location="cpu", weights_only=True)["model"])
            omegas = (0, 1)
        for omega in omegas:
            point = old_dir / ("beam_temperature-1" if omega is None else f"beam_omega-{omega}")
            archived_point = read(point / "point.json")
            check(archived_point["checkpoint"] == digest and archived_point["input_manifest_sha256"] ==
                  inputs.manifest_sha256, f"Archived evaluation provenance differs at {point}")
            archive_paths[f"{run}/{omega}"] = str(point)
            archived = pd.read_parquet(point / "recommendations.parquet", columns=["user_id","rank","item_id"])
            archived = archived.pivot(index="user_id", columns="rank", values="item_id").sort_index(axis=1)
            for batch in loader:
                names = [inputs.dm.id2user[i] for i in batch["user_ids"].tolist()]
                history = unique_history(batch)
                targets = batch["target_item_ids"].reshape(-1)
                with (nullcontext() if omega is None else model.decoder_condition(float(omega))):
                    outputs = [decode(model, batch, trie, decoder="beam", k=10, normalized=norm)
                               for norm in (False, True)]
                    (old, old_score), (new, new_score) = outputs
                    combined = torch.cat((old, new), dim=1)
                    paths = trie.tokens[combined]
                    raw = model if omega is None else model.base
                    logits = raw.candidate_token_logits(batch, candidate_token_ids=paths)
                    full = logits.log_softmax(-1).gather(-1, paths.unsqueeze(-1)).squeeze(-1).sum(-1)
                    eligible = trie.transitions(logits, combined, history)[0].sum(-1)
                check((combined.ge(1) & combined.le(trie.n)).all() and
                      not (combined[..., None] == history[:, None]).any(), "Ineligible recommendation")
                for items, returned in outputs:
                    check(items.sort(1).values.diff(dim=1).ne(0).all(), "Duplicate recommendation")
                    check((returned.diff(dim=1) <= 1e-5).all(), "Scores out of rank order")
                torch.testing.assert_close(old_score, full[:, :10], rtol=1e-5, atol=1e-4)
                torch.testing.assert_close(new_score, eligible[:, 10:], rtol=1e-5, atol=1e-4)
                reference_top = torch.tensor(archived.loc[names].to_numpy(dtype=np.int64))
                overlaps = (old[:, :, None] == new[:, None]).any(-1).sum(-1)
                old_metric, new_metric = ndcg(old, targets), ndcg(new, targets)
                for i, user in enumerate(names):
                    base = dict(run=run, omega=omega, checkpoint_sha256=digest, user_id=user,
                                target_item_id=int(targets[i]))
                    overlap = int(overlaps[i])
                    pairs.append(dict(**base, overlap_items=overlap, jaccard=overlap/(20-overlap),
                        rank_agreement=float((old[i] == new[i]).double().mean()), same_top1=bool(old[i,0]==new[i,0]),
                        old_ndcg=float(old_metric[i]), eligible_ndcg=float(new_metric[i]),
                        archived_old_rank_agreement=float((old[i]==reference_top[i]).double().mean()),
                        archived_old_ndcg=float(ndcg(reference_top[i:i+1], targets[i:i+1])[0])))
                    for mode, (items, returned), offset in zip(("full_vocab","eligible_children"),outputs,(0,10)):
                        for rank, item in enumerate(items[i].tolist()):
                            scores.append(dict(**base, rule=mode, rank=rank+1, item_id=item,
                                beam_logp=float(returned[i,rank]), full_vocab_logp=float(full[i,offset+rank]),
                                eligible_logp=float(eligible[i,offset+rank]), in_history=False))
    outcome = pd.DataFrame(pairs)
    records = pd.DataFrame(scores)
    records.to_parquet(output / "rank_scores.parquet", index=False)
    outcome.to_parquet(output / "paired_users.parquet", index=False)
    summary = outcome.groupby(["run","omega"],dropna=False).agg(
        users=("user_id","nunique"), mean_overlap_items=("overlap_items","mean"),
        mean_jaccard=("jaccard","mean"), rank_agreement=("rank_agreement","mean"),
        same_top1_fraction=("same_top1","mean"), old_ndcg=("old_ndcg","mean"),
        eligible_ndcg=("eligible_ndcg","mean"), archived_old_ndcg=("archived_old_ndcg","mean"),
        archived_old_rank_agreement=("archived_old_rank_agreement","mean")).reset_index()
    all_ids = sorted(outcome.user_id.unique())
    check((summary.users == len(all_ids)).all() and len(all_ids)==users, "Different users across comparisons")
    summary["ndcg_change"] = summary.eligible_ndcg-summary.old_ndcg
    summary.to_csv(output / "summary.csv",index=False)
    err = np.abs(records.beam_logp - np.where(records.rule.eq("full_vocab"), records.full_vocab_logp,
                                                records.eligible_logp))
    audit = dict(split="validation", device="cpu", users=users, seed=seed, input_manifest_sha256=inputs.manifest_sha256,
                 sample_rule="sorted uniformly sampled validation row indices without replacement, NumPy default_rng",
                 ordered_user_ids_sha256=hashlib.sha256(json.dumps(all_ids).encode()).hexdigest(),
                 validation_rows=selected.tolist(), compared_rank_scores=len(records),
                 max_teacher_forced_score_error=float(err.max()), ineligible_items=0, duplicate_rows_within_top10=0,
                 archived_evaluation_directories=archive_paths,
                 scope="Paired decoding diagnostic on prior frozen weights and Pilot 2 best checkpoints; "
                       "subset outcomes describe scoring sensitivity and do not estimate the effect of retraining.")
    (output / "audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    describe(output,summary,audit)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--prior", type=Path, required=True)
    p.add_argument("--frozen-results", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--users", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    cfg = read(a.config)
    frozen = a.frozen_results or (ROOT / cfg["paths"]["output_root"] / "vast-results")
    diagnose(cfg, a.prior, frozen, a.output, a.users, a.seed)
