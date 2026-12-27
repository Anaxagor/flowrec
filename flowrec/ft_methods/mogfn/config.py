"""Translate the strict two-objective YAML contract into the existing training arguments."""
from pathlib import Path
import yaml

from .preferences import DISTRIBUTIONS

PROTOCOL = "mogfn-eligible-v2"


def training_args(path):
    doc = yaml.safe_load(Path(path).read_text())
    fields = {
        "objective":"sft_weight auxiliary_loss rho sft_to_conditioner",
        "reward":"scalarization tau",
        "preferences":"distribution alpha injection encoding",
        "sampling":"strategy num_auxiliary_trajectories exploration_epsilon include_positive_in_auxiliary",
        "generation":"constrain_valid_sequences strict_constraints normalization exclude_seen_items num_beams num_return_sequences",
        "selection":"metric objectives accuracy_metric accuracy_omega min_accuracy_ratio",
    }
    if not isinstance(doc,dict) or set(doc)!=set(fields):
        raise ValueError("Invalid protocol sections")
    for section, keys in fields.items():
        if not isinstance(doc[section],dict) or set(doc[section])!=set(keys.split()):
            raise ValueError(f"Unknown or missing settings in {section}")
    obj,rew,p,s,g,sel = (doc[k] for k in fields)
    if (obj["sft_weight"] != 1 or not isinstance(obj["sft_to_conditioner"],bool)
            or rew != dict(scalarization="geometric",tau=8)):
        raise ValueError("The hybrid protocol uses SFT weight one and geometric reward to power eight")
    if (g["normalization"] != "eligible_children" or
            not all(g[k] is True for k in ("exclude_seen_items","strict_constraints","constrain_valid_sequences"))):
        raise ValueError("Use strict eligible_children generation and exclude history")
    if (sel["metric"] != "constrained_hypervolume" or sel["objectives"] != ["ndcg@10","novelty@10"]
            or sel["accuracy_metric"] != "ndcg@10" or sel["accuracy_omega"] != 1):
        raise ValueError("Incompatible checkpoint selection")
    if p["distribution"] == "dirichlet":
        dist = {(1,1):"uniform",(.5,.5):"dir_05_05",(2,2):"dir_2_2",(5,1):"dir_5_1"}.get(tuple(p["alpha"]))
    elif p["distribution"] == "endpoints" and p["alpha"] is None:
        dist = "endpoints"
    else:
        dist = None
    if dist not in DISTRIBUTIONS:
        raise ValueError("Unknown preference distribution")
    strategy = s["strategy"]
    gold = s["include_positive_in_auxiliary"]
    draws = s["num_auxiliary_trajectories"]
    if (not isinstance(gold,bool) or strategy not in ("policy","target","curriculum")
            or type(draws) is not int or draws<1 or (gold and strategy!="curriculum")):
        raise ValueError("Invalid trajectory group")
    if strategy=="curriculum":
        if draws != 3+int(gold):
            raise ValueError("Curriculum uses three negatives")
        strategy="curriculum" if gold else "curriculum_three"
        draws=3
    if strategy!="policy" and s["exploration_epsilon"] is not None:
        raise ValueError("Set exploration_epsilon to null outside policy sampling")
    args = ["--section5",f"--loss={obj['auxiliary_loss']}", f"--rho={obj['rho']}",
            f"--injection={p['injection']}",f"--encoding={p['encoding']}",
            f"--omega-distribution={dist}",f"--accuracy-floor={sel['min_accuracy_ratio']}",
            f"--path-sampler={strategy}",f"--auxiliary-draws={draws}",
            f"--num-beams={g['num_beams']}",f"--num-return-sequences={g['num_return_sequences']}",
            f"--test-beams={g['num_beams']}"]
    if not obj["sft_to_conditioner"]:
        args.append("--detach-conditioner")
    if strategy=="policy":
        args.append(f"--exploration-epsilon={s['exploration_epsilon']}")
    return args
