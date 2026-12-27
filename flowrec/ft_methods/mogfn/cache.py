"""One immutable log-reward matrix for all preferences. Row IDs are train example_indices."""
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from flowrec.evaluation.topk_recommendations import sha256_file
from .scalarization import eligible_mask, log_components


def identity(bundle, root, n, tokens):
    data = root / "inputs/beauty"
    sources = ("train.parquet", "semantic_ids.json", "item_features.parquet",
               "id_maps.json", "sasrec/best.pt")
    return dict(schema=1, dataset="beauty", split="train", bundle=bundle,
                rows=n, items=len(tokens), teacher="sasrec", transformation="log(max(sigmoid(z),1e-6)),log(max(V,1e-6))",
                catalog=hashlib.sha256(tokens.cpu().contiguous().numpy().tobytes()).hexdigest(),
                files={f: sha256_file(data/f) for f in sources},
                code={f:sha256_file(Path(f)) for f in ("flowrec/data/indexed_batches.py",
                    "scripts/beauty_conditional/train.py", "flowrec/ft_methods/mogfn/scalarization.py",
                    "flowrec/ft_methods/mogfn/cache.py")})


@torch.inference_mode()
def build(folder, spec, novelty, ordered_batches, *, logits=False):
    n, m = spec["rows"], spec["items"]
    if tuple(novelty.shape) != (m,) or not torch.isfinite(novelty).all():
        raise ValueError("Invalid catalog novelty")
    folder.mkdir(parents=True, exist_ok=False)
    if shutil.disk_usage(folder).free < n*m*4*(1+int(logits))+64*1024**2:
        raise OSError("Insufficient space for the geometric reward cache")
    fields = ["log_s"] + (["logits"] if logits else [])
    files = {f:np.lib.format.open_memmap(folder/(f+".npy"), mode="w+", dtype="float32", shape=(n,m))
             for f in fields}
    np.save(folder/"log_v.npy", novelty.double().clamp_min(1e-6).log().cpu().numpy())
    offset = 0
    for indices, scores in ordered_batches:
        end = offset + len(indices)
        if (indices.tolist() != list(range(offset,end)) or end > n or
                tuple(scores.shape) != (end-offset,m) or not torch.isfinite(scores).all()):
            raise ValueError("Invalid teacher scores or example order")
        log_s,_ = log_components(scores, novelty, tau=1)
        files["log_s"][offset:end] = log_s.float().cpu().numpy()
        if logits:
            files["logits"][offset:end] = scores.cpu().numpy()
        offset = end
    if offset != n:
        raise ValueError("Incomplete training cache")
    for mat in files.values():
        mat.flush()
    manifest = dict(identity=spec, hashes={f:sha256_file(folder/(f+".npy")) for f in [*fields,"log_v"]})
    tmp = folder/"manifest.tmp"
    tmp.write_text(json.dumps(manifest, indent=2))
    tmp.replace(folder/"manifest.json")


class RewardCache:
    def __init__(self, folder, spec):
        self.manifest = json.loads((folder/"manifest.json").read_bytes())
        if self.manifest["identity"] != spec:
            raise ValueError("Reward cache provenance mismatch")
        self.arrays = {}
        hashes = self.manifest["hashes"]
        if set(hashes) not in ({"log_s","log_v"}, {"log_s","log_v","logits"}):
            raise ValueError("Unexpected reward cache fields")
        for field,digest in hashes.items():
            path = folder / (field+".npy")
            if sha256_file(path) != digest:
                raise ValueError(f"Corrupt reward cache {field}")
            a = np.load(path, mmap_mode="r", allow_pickle=False)
            shape = (spec["items"],) if field=="log_v" else (spec["rows"],spec["items"])
            if a.shape != shape or a.dtype != (np.float64 if field=="log_v" else np.float32):
                raise ValueError("Unexpected reward cache dimensions or dtype")
            self.arrays[field] = a
        self.novelty = torch.from_numpy(self.arrays["log_v"].copy())

    def lookup(self, indices, history, omega, tau):
        idx = indices.detach().cpu().numpy()
        if (idx.shape != (len(history),) or idx.dtype.kind not in "iu" or
                (idx < 0).any() or (idx >= len(self.arrays["log_s"])).any()):
            raise IndexError("Invalid reward cache indices")
        def take(field):
            return torch.from_numpy(self.arrays[field][idx]).to(history.device)
        w = omega.double().reshape(-1,1)
        values = tau * (w*take("log_s").double() + (1-w)*self.novelty.to(history.device))
        mask = eligible_mask(history, values.size(1))
        if not mask.any(1).all():
            raise ValueError("No eligible items")
        q = values.masked_fill(~mask, -torch.inf).softmax(1)
        return q, take("logits") if "logits" in self.arrays else None
