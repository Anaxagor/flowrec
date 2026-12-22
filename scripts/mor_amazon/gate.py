"""Stage-0 decisions use only the selected validation checkpoint and matched frozen comparator."""
import hashlib
import json
from pathlib import Path
import math
from scripts.beauty_conditional.evaluate import OMEGAS, _write_json
from flowrec.evaluation.topk_recommendations import sha256_file

PRIMARY='M1_vargrad_self'


def read(path):
    return json.loads(Path(path).read_text())


def decision(values, baseline):
    if len(values)!=6 or len(baseline)!=6 or not all(math.isfinite(x) for x in (*values,*baseline)):
        raise ValueError('Expected six finite validation points per method')
    # Both vectors are in increasing omega order (0 ... 1).
    span=values[0]-values[-1]
    reference=baseline[0]-baseline[-1]
    monotone=all(a>=b for a,b in zip(values, values[1:]))
    near_endpoint=values[-2]-values[-1]
    return dict(passed=bool(reference>0 and monotone and span>=0.8*reference and near_endpoint>=.03),
                monotone=monotone,span=span,baseline_span=reference,delta_08_minus_10=near_endpoint,
                span_ratio=span/reference if reference>0 else None,omegas=list(OMEGAS),
                novelty=values,baseline_novelty=baseline)


def cell_gate(root,dataset,backbone):
    cell=Path(root)/dataset/backbone
    run=cell/'runs'/PRIMARY/'seed-42'
    complete=read(run/'complete.json')
    selected=read(run/'selection.json')
    digest=sha256_file(run/'best.pt')
    if digest!=selected['checkpoint_sha256']:
        raise ValueError('Stage-0 checkpoint does not match selection')
    def points(base,name):
        records=[]
        for w in OMEGAS:
            p=read(base/f'beam_omega-{w:g}'/'point.json')
            if p['split']!='validation' or p['dataset']!=dataset or p['backbone']!=backbone or p['run']!=name or p['omega']!=w or p['decoder']!='beam':
                raise ValueError(f'Gate point identity mismatch: {base}')
            records.append(p)
        return records
    m=points(run/'selected'/PRIMARY/'validation',PRIMARY)
    b=points(cell/'controls'/'B0b_v005'/'validation','B0b_v005')
    if any(p['checkpoint']!=digest for p in m) or len({p['input_manifest_sha256'] for p in m+b})!=1:
        raise ValueError('Stage-0 checkpoint or dataset identity changed')
    if any(p['users']!=dict(beauty=22363,instruments=22636)[dataset] for p in m+b):
        raise ValueError('Incomplete stage-0 validation')
    return dict(dataset=dataset,backbone=backbone,seed=42,source='selected_validation',
                best_sha256=digest,**decision([p['novelty'] for p in m],[p['novelty'] for p in b]))


def authorize(root,dataset,backbone,method,seed):
    cell=Path(root)/dataset/backbone
    check=read(cell/'preflight.json')
    if (check.get('passed') is not True or check.get('dataset')!=dataset or check.get('backbone')!=backbone
        or check.get('input_manifest_sha256')!=sha256_file(Path(root)/'inputs'/dataset/'manifest.json')):
        raise ValueError('Preflight has not passed')
    if (method,seed)==(PRIMARY,42):
        return
    gate=cell_gate(root,dataset,backbone)
    if not gate['passed']:
        raise ValueError(f'Cell failed stage-0 controllability gate: {gate}')
