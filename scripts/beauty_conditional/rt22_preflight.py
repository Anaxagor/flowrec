"""Real-input CPU gate for the full-backbone RT22 matrix."""
import argparse
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from flowrec.data.indexed_batches import create_indexed_parts
from .evaluate import _logits, decode
from .inputs import load_inputs, read_json
from .rt21_losses import load_rt21_shortlist, valid_logp
from .rt22_losses import full_backbone_loss, sparse_sasrec_log_policy
from .rt22_model import RT22ConditionalTiger
from .rt22_train import RUNS, module_norm, optimizer_groups
from .train import EligibleTrie, _write, eligible_mask, teacher_scores, unique_history


class CatalogAllocationAudit(TorchDispatchMode):
    def __init__(self, batch, catalog):
        self.forbidden = {(n,k) for n in (batch,batch*8) for k in (catalog,catalog+1)}
        self.operations = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        output = func(*args, **(kwargs or {}))
        self.operations += 1
        for tensor in tree_leaves(output):
            if isinstance(tensor,torch.Tensor) and tuple(tensor.shape) in self.forbidden:
                raise RuntimeError(f'{func} materialized {tuple(tensor.shape)}')
        return output


def check(config, directory, source_shortlist):
    torch.manual_seed(43)
    inputs = load_inputs(read_json(config))
    ref = inputs.model.cpu().eval().requires_grad_(False)
    inputs.teacher.cpu().eval().requires_grad_(False)
    ds, collate = create_indexed_parts(inputs.dm,None)
    ids = torch.tensor([0,317,3920,8901,28200,39100])
    batch = collate(ids.tolist())
    trie = EligibleTrie(inputs.tokens,'cpu')
    history = unique_history(batch)
    a,b,meta = load_rt21_shortlist(inputs,source_shortlist)
    candidates = trie.tokens[torch.stack((a[ids],b[ids],batch['target_item_ids'].reshape(-1)),dim=1)]
    with torch.no_grad():
        pool, scores = decode(ref,batch,trie,decoder='beam',k=100,normalized=True)
        sft_joint = (scores.double()+8*inputs.novelty[pool].double().clamp_min(.05).log()).argmax(1)
        dense = teacher_scores(inputs.teacher,batch)
        z = dense.double().masked_fill(~eligible_mask(history,trie.n),-torch.inf).logsumexp(1)
        sparse = sparse_sasrec_log_policy(inputs.teacher,batch,pool[:,:8],z)
        torch.testing.assert_close(sparse,dense.gather(1,pool[:,:8]-1).double()-z[:,None],atol=5e-6,rtol=0.)
    anchors = dict(teacher_top=a[ids],joint_top=b[ids],sasrec_log_z=z,sft_top=pool[:,0],
                   sft_joint_top=pool.gather(1,sft_joint[:,None]).squeeze(1))

    head = RT22ConditionalTiger(ref,head_conditioning=True).eval()
    with torch.no_grad():
        base_logits = ref.candidate_token_logits(batch,candidate_token_ids=candidates)
        base_ids = decode(ref,batch,trie,decoder='beam',k=10,normalized=True)[0]
        base_lp = valid_logp(ref,ref.cache_history_encoding(batch),trie,history,pool[:,:8])
        for w in (0.,.5,1.):
            with head.decoder_condition(w):
                assert torch.equal(head.base.candidate_token_logits(batch,candidate_token_ids=candidates),base_logits)
                assert torch.equal(decode(head,batch,trie,decoder='beam',k=10,normalized=True)[0],base_ids)
                assert torch.equal(valid_logp(head.base,head.encoded_batch(batch),trie,history,pool[:,:8]),base_lp)
        head.conditioner[-1].weight.normal_(std=.03)
        head.model.lm_head.up.weight.normal_(std=.03)
        w = torch.linspace(0,1,len(ids))
        pref = trie.tokens[pool[:,:10]]
        prefixes = pref.new_full((*pref.shape[:2],1),head.decoder_start_token_id)
        prefixes = torch.cat((prefixes,pref[:,:,:-1]),dim=2)
        packed_delta = 0.
        with head.decoder_condition(w):
            enc = head._history_encoder_outputs(batch)
            for depth in range(1,prefixes.shape[-1]+1):
                prefix = prefixes[:,:,:depth]
                packed = _logits(head,enc,prefix)
                separate = torch.cat([_logits(head,enc,prefix[:,i:i+1]) for i in range(10)],dim=1)
                torch.testing.assert_close(packed,separate,rtol=2e-5,atol=1e-5)
                packed_delta = max(packed_delta,(packed-separate).abs().max().item())

    diagnostics = {}
    omega = torch.tensor([0.,.1,.4,.6,.9,1.])
    for name,(method,use_head,tilt) in RUNS.items():
        torch.manual_seed(43)
        model = RT22ConditionalTiger(ref,head_conditioning=use_head).eval()
        backbone, conditioner = optimizer_groups(model)
        torch.manual_seed(43)
        audit = CatalogAllocationAudit(len(ids),trie.n)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],record_shapes=True) as profiler:
            with audit:
                loss, metrics = full_backbone_loss(model,ref,inputs,trie,batch,omega,method,anchors,tilt)
                loss.backward()
        assert not any(tuple(shape) in audit.forbidden for event in profiler.events() for shape in event.input_shapes)
        grads = dict(base=module_norm(backbone),conditioner=module_norm(conditioner))
        if use_head:
            grads['head_up'] = module_norm(model.model.lm_head.up.parameters())
            grad = model.conditioner[-1].weight.grad
            grads['film'] = grad[model.bias_size:model.bias_size+2*model.config.d_model].norm().item()
        assert torch.isfinite(loss) and all(0.<v<float('inf') for v in grads.values())
        assert all(p.grad is None for p in ref.parameters())
        diagnostics[name] = dict(loss=loss.item(),gradients=grads,audited_ops=audit.operations,
                                 profiler_events=len(profiler.events()),**metrics)
    directory.mkdir(exist_ok=True,parents=True)
    _write(directory/'preflight.json',dict(input_manifest_sha256=inputs.manifest_sha256,
        shortlist_sha256=meta['sha256'],train_rows=len(ds),probe_rows=ids.tolist(),zero_init_omega=[0,.5,1],
        raw_and_eligible_logit_max_abs_delta=0,beam10_exact=True,packed_max_abs_delta=packed_delta,
        sparse_sasrec_max_abs_delta=(sparse-(dense.gather(1,pool[:,:8]-1).double()-z[:,None])).abs().max().item(),
        dense_catalog_steps=0,runs=diagnostics))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--source-shortlist',required=True,type=Path)
    a=p.parse_args()
    check(a.config,a.output,a.source_shortlist)
