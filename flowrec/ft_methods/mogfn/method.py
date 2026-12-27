"""Protocol-wide ordering of candidate checkpoints and routing of hybrid gradients."""
import math


def rank(row, metric="beam_hv", *, floor=None):
    if metric == "ndcg5":
        return row["ndcg5"], -row["epoch"]
    if metric != "beam_hv":
        raise ValueError(f"Unknown epoch selection metric {metric}")
    if floor is not None:
        if not math.isfinite(row["accuracy_ratio"]):
            raise ValueError("Invalid accuracy ratio")
        if row["accuracy_ratio"] < floor:
            return None
    tail = row["beam_tail_ndcg"]
    if not math.isfinite(row["beam_hv"]) or (tail is not None and not math.isfinite(tail)):
        raise ValueError("Invalid validation values")
    return row["beam_hv"], tail if tail is not None else -1, -row["epoch"]


def select_epoch(history, metric="beam_hv", *, floor=None):
    best = key = None
    for row in history:
        candidate = rank(row, metric, floor=floor)
        if candidate is not None and (key is None or candidate > key):
            best, key = row, candidate
    return best


def should_stop(history, *, metric, floor, min_epochs, max_epochs, patience):
    # The initial SFT is a reference for the constraint, never an eligible epoch.
    best = select_epoch(history, metric, floor=floor)
    last_gain = max(min_epochs, best["epoch"] if best else 0)
    return len(history) >= max_epochs or (bool(history) and history[-1]["epoch"] - last_gain >= patience)


def paired_backward(model, sft, weighted_aux, detach):
    sft.backward(inputs=list(model.base.parameters()) if detach else None, retain_graph=True)
    weighted_aux.backward()
