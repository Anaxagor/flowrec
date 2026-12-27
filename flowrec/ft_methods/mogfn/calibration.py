import math
import torch


def _norm(loss, parameters, retain_graph=False):
    gradients = torch.autograd.grad(loss, parameters, retain_graph=retain_graph)
    norm = torch.stack([x.detach().norm().double() for x in gradients]).norm().item()
    if not math.isfinite(norm) or norm <= 0:
        raise FloatingPointError(f"Zero or non-finite calibration gradient {norm}")
    return norm


def gradients(model, sft, aux, lam, detach):
    # Raw gradients before routing, followed by norms actually applied before clipping.
    result = {}
    for name, module in (("tiger", model.base), ("conditioner", model.conditioner)):
        params = list(module.parameters())
        a, b = [torch.autograd.grad(x, params, retain_graph=True) for x in (sft, aux)]
        aa, bb, ab = [sum((u.float()*v.float()).sum() for u,v in zip(x,y)).item()
                      for x,y in ((a,a),(b,b),(a,b))]
        scale = 0 if detach and name == "conditioner" else 1
        result[name] = dict(sft=math.sqrt(aa), aux=math.sqrt(bb),
                            applied_sft=scale*math.sqrt(aa), weighted_aux=lam*math.sqrt(bb),
                            cosine=ab/math.sqrt(aa*bb) if aa*bb else None,
                            combined=math.sqrt(max(0., scale*aa + lam*lam*bb + 2*scale*lam*ab)))
        if name == "conditioner" and getattr(model, "injection", None) == "hypernetwork":
            from .conditioning import HYPER_RANK
            dim = module[0].out_features
            start = HYPER_RANK * dim
            stop = start + HYPER_RANK * ((module[-1].out_features - start) // (HYPER_RANK + 1))
            result[name]["low_rank_b_grad"] = sum(x[start:stop].norm().item() for x in b[-2:])
    return result


def calibrate(norms, rho):
    if not norms or not math.isfinite(rho) or rho <= 0:
        raise ValueError("Invalid calibration batch or rho")
    if any(not 0 < row[key] < math.inf for row in norms for key in ("sft", "aux")):
        raise FloatingPointError("Zero or non-finite calibration gradient")
    value = rho * sum(row["sft"] for row in norms) / sum(row["aux"] for row in norms)
    if not math.isfinite(value) or value <= 0:
        raise FloatingPointError("Invalid auxiliary coefficient")
    return value
