"""GRPO (MiniOneRec) fine-tuning of the exp2 TIGER and GPT-2 initial models.

One JSON config describes one run, with the same sections as
``scripts/run_tiger.py``: ``data``, ``dataset``, ``dataloader``, ``model``,
``method``, ``training`` and ``optimizer``. ``method.name`` must be
``"mini-one-rec"``. The model is GPT-2 when ``model.name`` is ``"gpt2"`` or
the model section has ``num_layers`` but no ``num_encoder_layers``; otherwise
it is TIGER. Initial weights come from ``model.checkpoint_path``, for example
``checkpoints/exp2/loo_split/initial/tiger/beauty/best.pt``.

An external ``method.reward_type`` (``binary``, ``similarity``, ``sasrec``,
``svd``, ``interaction``, ``mix`` or ``multiply``) selects the reward model of
the same name unless ``method.reward_model`` is set. Its settings go in
``method.reward``, ``method.sasrec`` and ``method.svd`` as in ``run_tiger.py``.

Validation selects the best epoch. The final test evaluates the best
checkpoint, or the last one without validation, with the ``training.test_*``
generation settings. Results are written to ``final_summary.json`` in a new run
directory under ``--experiments-dir``, or under the config's
``experiments_dir``, or under ``experiments/rl``.

    python scripts/exp2-tuned-params/run_rl.py --config <config.json>
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from flowrec.ft_methods.mini_one_rec import MiniOneRecConfig, MiniOneRecMethod
from flowrec.ft_methods.mini_one_rec.config import normalize_reward_type
from flowrec.models.gpt2 import GPT2RecModel
from flowrec.training.trainer import Trainer
from scripts import run_tiger

LOGGER = logging.getLogger("flowrec.run_rl")
DEFAULT_EXPERIMENTS_DIR = PROJECT_ROOT / "experiments" / "rl"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True, help="Path to a JSON experiment config.")
    parser.add_argument("--run-name", type=str, default=None, help="Short name for the run folder.")
    parser.add_argument("--device", type=str, default=None, help="Override device, e.g. cpu or cuda:0.")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    parser.add_argument("--max-epochs", type=int, default=None, help="Override training.max_epochs.")
    parser.add_argument("--max-steps", type=int, default=None, help="Override training.max_steps.")
    parser.add_argument("--experiments-dir", type=Path, default=None,
                        help="Parent of the run folder; defaults to the config's experiments_dir.")
    parser.add_argument("--plain-run-dir", action="store_true",
                        help="Use run-name as the exact run folder name without timestamp/hash.")
    return parser.parse_args(argv)


def model_kind(model_cfg: Mapping[str, Any]) -> str:
    name = str(model_cfg.get("name") or model_cfg.get("architecture") or model_cfg.get("type") or "").lower()
    if name in {"gpt2", "gpt-2"}:
        return "gpt2"
    if name in {"tiger", "t5"}:
        return "tiger"
    if "num_layers" in model_cfg and "num_encoder_layers" not in model_cfg:
        return "gpt2"
    return "tiger"


def build_gpt2_model(config: Mapping[str, Any], data, *, config_path: Path) -> GPT2RecModel:
    model_cfg = dict(config.get("model", {}))
    if data.sid_len is None or data.semantic_ids is None:
        raise ValueError("GPT-2 requires semantic IDs.")
    max_history_len = int(data.cfg.max_history_len)
    train_window_len = int(
        data.cfg.train_window_len if data.cfg.train_window_len is not None else max_history_len
    )
    dense_train_positions = 1 + (train_window_len + 1) * int(data.sid_len) - 1
    generation_positions = 1 + max_history_len * int(data.sid_len) + int(data.sid_len)
    required_positions = max(dense_train_positions, generation_positions)
    max_position_embeddings = int(
        model_cfg.get("max_position_embeddings", model_cfg.get("n_positions", required_positions))
    )
    if max_position_embeddings < required_positions:
        raise ValueError(
            "model.max_position_embeddings is too small for the resolved data config: "
            f"{max_position_embeddings} < {required_positions}."
        )
    dropout = float(model_cfg.get("dropout", 0.1))
    model = GPT2RecModel(
        codebook_size=int(model_cfg.get("codebook_size", 256)),
        sem_id_len=int(data.sid_len),
        semantic_id_mapping=data.semantic_ids,
        embedding_dim=int(model_cfg.get("embedding_dim", model_cfg.get("n_embd", 128))),
        num_heads=int(model_cfg.get("num_heads", model_cfg.get("n_head", 4))),
        num_layers=int(model_cfg.get("num_layers", model_cfg.get("n_layer", 4))),
        dim_feedforward=int(model_cfg.get("dim_feedforward", model_cfg.get("n_inner", 512))),
        dropout=dropout,
        attention_dropout=float(model_cfg.get("attention_dropout", dropout)),
        residual_dropout=float(model_cfg.get("residual_dropout", dropout)),
        embedding_dropout=float(model_cfg.get("embedding_dropout", dropout)),
        layer_norm_eps=float(model_cfg.get("layer_norm_eps", 1e-5)),
        initializer_range=float(model_cfg.get("initializer_range", 0.02)),
        max_position_embeddings=max_position_embeddings,
        num_beams=int(model_cfg.get("num_beams", 20)),
        num_return_sequences=int(model_cfg.get("top_k", model_cfg.get("num_return_sequences", 20))),
        fast_greedy_generation=bool(model_cfg.get("fast_greedy_generation", True)),
        user_ids_count=int(model_cfg.get("user_ids_count", 0)),
    )
    checkpoint = model_cfg.get("checkpoint_path")
    if checkpoint is not None:
        checkpoint_path = run_tiger.resolve_experiment_path(checkpoint, config_path=config_path)
        LOGGER.info("Loading GPT-2 model weights from checkpoint: %s", checkpoint_path)
        run_tiger.load_model_state_dict(model, checkpoint_path)
    if bool(config.get("training", {}).get("gradient_checkpointing", False)):
        model.model.gradient_checkpointing_enable()
        model.model.config.use_cache = False
        LOGGER.info("Enabled GPT-2 gradient checkpointing.")
    return model


def build_model(config: Mapping[str, Any], data, *, config_path: Path):
    if model_kind(config.get("model", {})) == "gpt2":
        return build_gpt2_model(config, data, config_path=config_path)
    return run_tiger.build_model(config, data, config_path=config_path)


def build_method(
    config: Mapping[str, Any],
    model,
    *,
    data,
    train_loader,
    config_path: Path,
) -> MiniOneRecMethod:
    training = dict(config.get("training", {}))
    model_cfg = dict(config.get("model", {}))
    method_cfg = dict(config.get("method", {}))
    name = str(method_cfg.get("name", "")).lower()
    if name != "mini-one-rec":
        raise ValueError(f"run_rl.py trains method.name='mini-one-rec', got {name!r}.")

    model_defaults = model.config_dict()
    top_k = int(model_cfg.get("top_k", model_defaults["num_return_sequences"]))
    generation_num_beams = int(
        training.get("generation_num_beams", model_cfg.get("num_beams", model_defaults["num_beams"]))
    )
    generation_num_return_sequences = int(
        training.get("generation_num_return_sequences", min(top_k, generation_num_beams))
    )

    reward_type = normalize_reward_type(method_cfg.get("reward_type", "rule_rank"))
    reward_name = str(method_cfg.pop("reward_model", reward_type)).lower()
    if normalize_reward_type(reward_name) != reward_type:
        raise ValueError(
            f"method.reward_type={reward_type!r} and method.reward_model={reward_name!r} "
            "select different rewards."
        )
    reward_cfg = dict(method_cfg.pop("reward", {}))
    svd_cfg = dict(method_cfg.pop("svd", {}))
    sasrec_cfg = dict(method_cfg.pop("sasrec", {}))
    reward_model = None
    if normalize_reward_type(reward_name) != "rule_rank":
        sasrec_model = (
            run_tiger.build_sasrec_teacher_model(data, sasrec_cfg, config_path=config_path)
            if run_tiger.reward_config_requires_model(reward_name, reward_cfg, "sasrec")
            else None
        )
        # allow_default_rating=False builds the binary reward instead of returning None.
        reward_model = run_tiger.build_reward_model(
            reward_name,
            data=data,
            train_loader=train_loader,
            config_path=config_path,
            seed=int(config.get("seed", 42)),
            reward_cfg=reward_cfg,
            svd_cfg=svd_cfg,
            svd_model=None,
            sasrec_model=sasrec_model,
            reward_epsilon=float(method_cfg.get("reward_epsilon", 1e-6)),
            allow_default_rating=False,
        )

    defaults = {
        "evaluate_generation": bool(training.get("evaluate_generation", True)),
        "generation_topk": tuple(
            training.get("generation_topk", [5, 10, min(20, generation_num_return_sequences)])
        ),
        "generation_num_beams": generation_num_beams,
        "generation_num_return_sequences": generation_num_return_sequences,
        "generation_constrain_valid_sequences": bool(
            training.get("generation_constrain_valid_sequences", True)
        ),
        "generation_exclude_seen_items": bool(training.get("generation_exclude_seen_items", False)),
    }
    defaults.update(method_cfg)
    return MiniOneRecMethod(MiniOneRecConfig.from_dict(defaults), reward_model=reward_model)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config_path = run_tiger.resolve_config_path(args.config)
    config = run_tiger.load_json(config_path)
    run_tiger.validate_required_checkpoint_inputs(config, config_path=config_path)

    if args.seed is not None:
        config["seed"] = args.seed
    if args.max_epochs is not None:
        config.setdefault("training", {})["max_epochs"] = args.max_epochs
    if args.max_steps is not None:
        config.setdefault("training", {})["max_steps"] = args.max_steps

    seed = int(config.get("seed", 42))
    run_tiger.seed_everything(seed)

    experiments_dir = args.experiments_dir or Path(config.get("experiments_dir", DEFAULT_EXPERIMENTS_DIR))
    run_name = args.run_name or str(config.get("experiment_name", "rl"))
    run_dir = run_tiger.create_run_dir(experiments_dir, run_name, config, plain=bool(args.plain_run_dir))
    run_tiger.setup_logging(run_dir)
    LOGGER.info("Run directory: %s", run_dir)
    LOGGER.info("Config: %s", config_path)

    data_cfg = run_tiger.build_data_config(config, config_path=config_path)
    data = run_tiger.build_data_module(data_cfg)
    data.setup()
    if data.semantic_ids is None or data.sid_len is None:
        raise ValueError("GRPO training requires data.semantic_id_path.")

    train_loader = data.train_dataloader()
    val_loader = data.val_dataloader()
    test_loader = data.test_dataloader()

    model = build_model(config, data, config_path=config_path)
    if data.cfg.train_example_layout not in model.supported_train_layouts:
        raise ValueError(
            f"Model {model.__class__.__name__} does not support "
            f"train_example_layout={data.cfg.train_example_layout!r}; "
            f"supported: {model.supported_train_layouts}."
        )
    init_checkpoint_path = config.get("training", {}).get("init_checkpoint_path")
    if init_checkpoint_path is not None:
        resolved_init = run_tiger.resolve_experiment_path(init_checkpoint_path, config_path=config_path)
        LOGGER.info("Loading initial model weights from %s", resolved_init)
        run_tiger.load_model_state_dict(
            model, resolved_init, strict=bool(config.get("training", {}).get("init_checkpoint_strict", True))
        )
    method = build_method(config, model, data=data, train_loader=train_loader, config_path=config_path)
    trainer_cfg = run_tiger.build_trainer_config(config, run_dir)

    resolved = {
        "config_path": str(config_path),
        "run_dir": str(run_dir),
        "seed": seed,
        "data": asdict(data_cfg),
        "data_summary": data.summary(),
        "model": model.config_dict(),
        "method": run_tiger.resolved_method_config(method, config),
        "trainer": trainer_cfg.to_dict(),
        "optimizer": config.get("optimizer", {}),
    }
    run_tiger.write_json(run_dir / "resolved_config.json", resolved)
    run_tiger.write_json(run_dir / "cli_args.json", vars(args))
    experiment_logger = run_tiger.build_experiment_logger(
        config,
        run_name=run_name,
        run_dir=run_dir,
        config_path=config_path,
        resolved_config=resolved,
        cli_args=vars(args),
    )
    LOGGER.info("Data summary: %s", json.dumps(data.summary(), sort_keys=True))
    LOGGER.info(
        "Model parameters: total=%s trainable=%s",
        f"{model.num_parameters():,}",
        f"{model.num_parameters(trainable_only=True):,}",
    )

    optimizer_cfg = config.get("optimizer", {})
    try:
        trainer = Trainer.from_optimizer_config(
            model=model,
            method=method,
            cfg=trainer_cfg,
            device=args.device,
            lr=float(optimizer_cfg.get("lr", 3e-4)),
            weight_decay=float(optimizer_cfg.get("weight_decay", 0.0)),
            betas=tuple(optimizer_cfg.get("betas", (0.9, 0.999))),
            eps=float(optimizer_cfg.get("eps", 1e-8)),
            logger=experiment_logger,
        )
        fit_result = trainer.fit(train_loader, val_loader)

        test_metrics: dict[str, float] = {}
        checkpoint_for_test = fit_result.best_checkpoint_path or fit_result.last_checkpoint_path
        if checkpoint_for_test is not None:
            trainer.load_checkpoint(checkpoint_for_test, load_optimizer=False, load_scheduler=False)
            training_cfg = config.get("training", {})
            test_num_beams = training_cfg.get("test_generation_num_beams")
            test_evaluate_generation = training_cfg.get("test_evaluate_generation")
            if test_evaluate_generation is None:
                test_evaluate_generation = bool(training_cfg.get("evaluate_generation", True)) or (
                    test_num_beams is not None
                )
            old_generation_cfg = run_tiger.override_generation_for_test(
                method,
                evaluate_generation=test_evaluate_generation,
                num_beams=test_num_beams,
                num_return_sequences=training_cfg.get(
                    "test_generation_num_return_sequences", config.get("model", {}).get("top_k")
                ),
                topk=training_cfg.get(
                    "test_generation_topk", [5, 10, min(20, int(config.get("model", {}).get("top_k", 20)))]
                ),
            )
            try:
                test_metrics = trainer.test(test_loader)
            finally:
                run_tiger.restore_generation_config(method, old_generation_cfg)

        summary = {
            "dataset": {**run_tiger.data_config_paths(data_cfg), **data.summary()},
            "model": model.config_dict(),
            "epochs_completed": int(trainer.state.epoch + 1),
            "steps_completed": int(trainer.state.global_step),
            "best_metric": trainer.state.best_metric,
            "best_epoch": trainer.state.best_epoch,
            "validation_metrics": fit_result.val_metrics,
            "test_metrics": test_metrics,
            "test_checkpoint": checkpoint_for_test,
            "best_checkpoint": fit_result.best_checkpoint_path,
            "last_checkpoint": fit_result.last_checkpoint_path,
            "experiment_dir": str(run_dir),
        }
        run_tiger.write_json(run_dir / "final_summary.json", summary)
        run_tiger.write_text_summary(run_dir / "final_summary.md", summary)
        run_tiger.log_final_summary(experiment_logger, summary, step=int(trainer.state.global_step))
        run_tiger.log_run_artifacts(experiment_logger, run_dir, step=int(trainer.state.global_step))
        LOGGER.info("Training finished. Final summary: %s", json.dumps(summary, sort_keys=True))
    finally:
        run_tiger.close_logger(experiment_logger)


if __name__ == "__main__":
    main()
