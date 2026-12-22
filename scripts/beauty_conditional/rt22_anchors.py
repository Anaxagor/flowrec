"""Pilot 2.2 train-only frozen normalized Beam-100 novelty anchors, with no SASRec dependency."""
import argparse
import hashlib
import json
import time
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from flowrec.data.indexed_batches import create_indexed_parts
from flowrec.evaluation.topk_recommendations import sha256_file
from scripts.run_tiger import build_data_config, build_data_module, build_model
from .evaluate import SIDTrie, decode
from .inputs import COUNTS, ROOT, Inputs, examples_by_split, mapping_digest, prepare_archived_tiger, read_json, require

SCHEMA = "beauty_rt22_train_beam100_alpha8_v1"
SFT_SHA = "1d866451bf5beaf01337abcc5a9e16f2e8ccc2917986e8bdd96016ef2e17e933"
HISTORY_KEYS = ("user_ids", "history_item_ids", "history_mask", "history_token_ids", "history_token_mask")


def train_digest(dm):
    digest = hashlib.sha256()
    for r in dm.train_dataset.examples.itertuples(index=False):
        hist = r.history_item_ids
        digest.update(np.asarray([r.user_id,r.target_position,r.target_item_id,len(hist),*hist],dtype="<i4").tobytes())
    return digest.hexdigest()


def load_teacher_free_inputs(config):
    """Build fresh TIGER and train/eval features using only their consumed authenticated files.

    A common input-manifest digest identifies the historical split and preprocessing. No
    SASRec checkpoint, sidecar, scoring factor or teacher-generated shortlist is opened.
    """
    paths = {k:(ROOT / config["paths"][k]).resolve() for k in
             ("tiger_checkpoint","reviews","metadata","semantic_ids","output_root")}
    root = paths["output_root"]
    receipt = root/"manifest.json"
    manifest = read_json(receipt)
    source = paths["tiger_checkpoint"].with_name("run_config.json")
    files = {k:v for k,v in paths.items() if k != "output_root"}
    files["tiger/run_config.json"] = source
    for k,path in files.items():
        require(sha256_file(path)==manifest["input_sha256"][k],f"Pilot input checksum differs: {k}")
    require(manifest["input_sha256"]["tiger_checkpoint"]==SFT_SHA, "Wrong initial TIGER")
    run = read_json(source)
    run["data"].update(reviews_path=str(paths["reviews"]), metadata_path=str(paths["metadata"]),
                       semantic_id_path=str(paths["semantic_ids"]))
    cfg = build_data_config(run,config_path=source)
    dm = build_data_module(replace(cfg,num_workers=0,persistent_workers=False,pin_memory=False,
        include_raw_in_batch=True,**config.get("input_batching",{})))
    dm.setup()
    require({k:len(v) for k,v in examples_by_split(dm).items()}==COUNTS and dm.num_items==12101 and dm.sid_len==4,
            "Beauty LOO split/catalog mismatch")
    require(mapping_digest(dm.id2item)==manifest["ordered_id2item_sha256"] and
            mapping_digest(dm.id2user)==manifest["ordered_id2user_sha256"] and
            train_digest(dm)==manifest["splits"]["train"]["ordered_examples_sha256"],"Train provenance mismatch")
    base = prepare_archived_tiger(build_model(run, dm, config_path=source))
    state = torch.load(paths["tiger_checkpoint"],map_location="cpu",weights_only=True)["model_state_dict"]
    require(torch.equal(state["item_semantic_ids"],base.item_semantic_ids),"SID table differs")
    base.load_state_dict(state,strict=True)
    tokens = torch.tensor([dm.semantic_ids[item] for item in dm.id2item[1:]],dtype=torch.long)
    for name in ("item_features.parquet","rqvae_vectors.npy"):
        require(sha256_file(root/"inputs"/name)==manifest["output_sha256"][name],f"Feature checksum mismatch: {name}")
    table = pd.read_parquet(root/"inputs/item_features.parquet")
    require(table.raw_item_id.tolist()==dm.id2item[1:] and np.array_equal(table.item_id,np.arange(1,dm.item_vocab_size)),
            "Item feature order mismatch")
    v = torch.from_numpy(np.load(root/"inputs/rqvae_vectors.npy",allow_pickle=False))
    result = Inputs(dm,base.eval(),None,tokens,
        torch.tensor(np.r_[0.,table.novelty],dtype=torch.float32), torch.cat([torch.zeros_like(v[:1]),v]),
        torch.tensor(np.r_[False,table["tail"]],dtype=torch.bool),sha256_file(receipt))
    return result


def winning_ids(items, scores, novelty):
    utility = scores.double() + 8.0 * novelty[items].double().log()
    # argmax returns the first index at a tie, exactly as the stable B0b ranker.
    return items.gather(1,utility.argmax(1,keepdim=True)).squeeze(1)


def load_anchors(inputs, directory):
    directory=Path(directory)
    meta=read_json(directory/"manifest.json")
    path=directory/"winner_ids.npy"
    n=len(inputs.dm.train_dataset)
    require(meta["schema"]==SCHEMA and meta["split"]=="train" and meta["production"] and
            n==meta["prepared_rows"]==COUNTS["train"] and meta["input_manifest_sha256"]==inputs.manifest_sha256
            and meta["ordered_train_examples_sha256"]==train_digest(inputs.dm)
            and meta["frozen_tiger_sha256"]==SFT_SHA and meta["alpha"]==8 and meta["beam_width"]==100
            and meta["token_normalization"]=="eligible_children" and sha256_file(path)==meta["sha256"],
            "Incomplete or incompatible normalized train Beam-100 anchors")
    a=np.load(path,allow_pickle=False)
    require(a.dtype==np.dtype("int32") and a.shape==(n,) and np.all((a>=1)&(a<=len(inputs.tokens))),
            "Wrong winner IDs")
    return torch.from_numpy(a).long(),meta


@torch.inference_mode()
def prepare(inputs, directory, *, device="cuda", batch_size=128, limit=None):
    directory=Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    if (directory/"manifest.json").is_file():
        if limit is None:
            return load_anchors(inputs,directory)[1]
        raise FileExistsError(f"Existing diagnostic in {directory}")
    require(batch_size>0 and (limit is None or 0<limit<=len(inputs.dm.train_dataset)), "Bad preparation size")
    require(device not in ("cuda","cuda:0") or torch.cuda.device_count()==1,"Expose one CUDA GPU")
    started=time.perf_counter()
    model=inputs.model.to(device).eval()
    dataset,collate=create_indexed_parts(inputs.dm,None)
    n=len(dataset) if limit is None else limit
    rows=np.empty(n,dtype=np.int32)
    trie=SIDTrie(inputs.tokens,device)
    novelty=inputs.novelty.to(device)
    require(torch.isfinite(novelty[1:]).all() and (novelty[1:] > 0).all(),"Invalid novelty")
    smoke_checked=0
    for start in range(0,n,batch_size):
        idx=list(range(start,min(start+batch_size,n)))
        source=collate(idx)
        require(source["example_indices"].tolist()==idx, "Train row order changed in collation")
        # Pass only the observed prefix and its masks; the train target never reaches Beam search.
        batch={key:source[key].to(device) for key in HISTORY_KEYS}
        items,scores=decode(model,batch,trie,decoder="beam",k=100,temperature=1.,normalized=True)
        chosen=winning_ids(items,scores,novelty)
        require((chosen>0).all() and not (chosen[:,None]==batch["history_item_ids"]).any(),"Ineligible winner")
        rows[start:start+len(idx)]=chosen.cpu().numpy()
        if limit is not None:
            sid=items.cpu().numpy()
            raw=scores.double().cpu().numpy()
            val=inputs.novelty.cpu().numpy().astype(float)
            require(np.isfinite(raw).all() and np.all(np.diff(raw,axis=1)<=1e-5)
                    and np.all(np.diff(np.sort(sid,axis=1),axis=1)>0),"Invalid diagnostic Beam pool")
            rank=np.argsort(-(raw+8*np.log(val[sid])),axis=1,kind="stable")[:,0]
            require(np.array_equal(sid[np.arange(len(idx)),rank],chosen.cpu().numpy()),"Rerank differs")
            smoke_checked+=len(idx)
    with TemporaryDirectory(dir=directory) as tmp:
        tmp=Path(tmp)
        np.save(tmp/"winner_ids.npy",rows,allow_pickle=False)
        meta=dict(schema=SCHEMA,split="train",production=limit is None,prepared_rows=n,beam_width=100,
            alpha=8,temperature=1.,token_normalization="eligible_children",input_manifest_sha256=inputs.manifest_sha256,
            ordered_train_examples_sha256=train_digest(inputs.dm),frozen_tiger_sha256=SFT_SHA,
            sha256=sha256_file(tmp/"winner_ids.npy"), dtype="int32",pad_id=0,
            source="sequential dm.train_dataset row positions only; history tokens and IDs, target excluded",
            utility="sum of 4 eligible-child-normalized token log probabilities + 8 * log(train novelty)",
            tie_break="first item in emitted descending frozen Beam-100 rank on equal float64 utility",
            torch_version=torch.__version__, device=device, hardware=(torch.cuda.get_device_name() if device.startswith("cuda") else "cpu"),
            peak_cuda_bytes=(torch.cuda.max_memory_allocated() if device.startswith("cuda") else 0),
            batch_size=batch_size, independent_cpu_stable_sort_rows=smoke_checked, elapsed_seconds=time.perf_counter()-started)
        (tmp/"manifest.json").write_text(json.dumps(meta,indent=2)+"\n")
        (tmp/"winner_ids.npy").replace(directory/"winner_ids.npy")
        (tmp/"manifest.json").replace(directory/"manifest.json")
    return meta


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--batch-size",type=int,default=128)
    p.add_argument("--limit",type=int,help="Diagnostic prefix only; training rejects its receipt")
    a=p.parse_args()
    print(json.dumps(prepare(load_teacher_free_inputs(read_json(a.config)),a.output,
                             device=a.device,batch_size=a.batch_size,limit=a.limit),indent=2))
