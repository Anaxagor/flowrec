import json
import sys
from types import SimpleNamespace

import torch

from scripts import sasrec_reward_analysis as analysis


def test_replay_uses_exp4_settings_unless_overridden(tmp_path, monkeypatch):
    root = tmp_path / "exp4-reward_ablation" / "run_rewards_ablation"
    run = root / "beauty" / "sasrec__deg1" / "seed_7"
    (run / "checkpoints").mkdir(parents=True)
    (run / "checkpoints" / "best.pt").touch()
    (run / "resolved_config.json").write_text(json.dumps({
        "seed": 7,
        "sampler": {
            "curriculum_steps": 120,
            "num_negatives": 5,
            "num_random_negatives": 2,
            "include_positive": True,
        },
        "reward_options": {"sasrec_transform": "softplus", "sasrec_temperature": 0.5},
    }))
    monkeypatch.setattr(analysis, "path_from_repo", lambda _: tmp_path)
    monkeypatch.setattr(sys, "argv", [
        "analysis", "--sft-artifacts", "tiger", "--mode", "replay", "--reward-temperature", "2",
    ])
    args = analysis.parse_args()
    assert analysis.discover_run_dir(args.dataset, args.run_dir) == run
    analysis.resolve_experiment_options(args, analysis.load_run_metadata(run))
    assert args.seed == 7
    assert args.easy_negative_steps == 120
    assert args.num_negatives == 5
    assert args.num_random_negatives == 2
    assert not args.tb_exclude_positive
    assert args.reward_transform == "softplus"
    assert args.reward_temperature == [2.0]


def test_recorder_counts_actual_negatives_across_curriculum_transition():
    recorder = analysis.SamplingRecorder(
        item_vocab_size=5, num_items=4, example_infos=[{"user_id": 7}],
        sasrec=None, catalog_lookup={}, row_to_item=torch.arange(1, 5),
        pct_batches_per_epoch=0,
    )
    for alpha, item in ((-0.5, 2), (0.5, 3)):
        trajectories = SimpleNamespace(
            is_positive=torch.tensor([[True, False, False]]),
            extra={
                "candidate_item_ids": torch.tensor([[1, item, 4]]),
                "curriculum_alpha": alpha,
            },
        )
        recorder.record_train(
            {"user_ids": torch.tensor([7])}, trajectories, torch.tensor([[10.0, 1.0, 2.0]]),
        )
    recorder.end_epoch(0)
    assert recorder.epoch_rows[0]["total_negatives"] == 4
    assert recorder.epoch_rows[0]["reward_mean"] == 1.5
    assert recorder.epoch_rows[0]["frac_easy"] == 0.5
    assert recorder.hard_neg_counts.tolist() == [0, 0, 0, 1, 1]
    assert recorder.per_epoch_user_data[0][0]["item_ids"].tolist() == [[2, 4], [3, 4]]
