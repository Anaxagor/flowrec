"""Audit the six full-backbone RT22 selections and the compatible Pilot 2.1 controls."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from flowrec.evaluation.topk_recommendations import sha256_file
from .evaluate import OMEGAS, _bootstrap_points, _difference, write_report
from .rt_report import collect_selected
from .rt21_report import GRIDS, audit_point, frozen_points, read
from .rt22_train import RUNS, BATCH, STEPS

METHODS = ('rt_vargrad', 'rt_grpo')
SPLITS = ('validation', 'test')


def collect(root, digest):
    rows = []
    for name in RUNS:
        folder = root/'training'/name
        config = read(folder/'config.json')
        done = read(folder/'complete.json')
        checkpoint = sha256_file(folder/'best.pt')
        if config['input_manifest_sha256'] != digest or config['batch_size'] != BATCH or \
                config['run'] != name or config['base_lr'] != 5e-5 or done['steps'] != STEPS or \
                done['checkpoint_sha256'] != checkpoint:
            raise ValueError(f'Bad training receipt for {name}')
        for split in SPLITS:
            expected = {(d,w) for d in ('beam','sample') for w in OMEGAS}
            for p in (root/'selected'/name/split).glob('*/point.json'):
                r = read(p)
                if (r['run'],r['split'],r['checkpoint']) != (name,split,checkpoint):
                    raise ValueError(f'Bad point identity {p}')
                expected.remove((r['decoder'],r['omega']))
                rows.append(dict(r,directory=str(p.parent),best_step=done['best_step']))
            if expected:
                raise ValueError(f'Missing {name}/{split} points {expected}')
    return rows


def extra_ild(rows, draws, seed):
    """Match the direct frozen singleton and rerank grids to per-user learned grid means."""
    groups = {}
    for r in rows:
        key = (r['split'],r['run'],r['decoder'])
        users = pd.read_parquet(Path(r['directory'])/'users.parquet',columns=['user_id','ild'])
        groups.setdefault(key,[]).append(users.set_index('user_id',verify_integrity=True).ild)
    output = []
    for split in SPLITS:
        means = {k[1:]:pd.concat(v,axis=1).sort_index().mean(axis=1)
                 for k,v in groups.items() if k[0]==split}
        for dec in ('beam','sample'):
            keys = [(r,dec) for r in RUNS] + [('frozen','rerank'),('frozen',dec)]
            frame = pd.concat([means[k] for k in keys],axis=1)
            if frame.isna().any().any():
                raise ValueError('ILD pairing has different user IDs')
            values = np.zeros((*frame.shape,4))
            values[:,:,0] = frame.to_numpy()
            boot = _bootstrap_points(values,np.ones(len(frame)),draws,seed)[:,:,0]
            for i,left in enumerate(keys[:len(RUNS)]):
                for j,right in enumerate(keys[len(RUNS):],len(RUNS)):
                    output.append(_difference('/'.join(left),'/'.join(right),'ild_grid_mean',
                        (frame.iloc[:,i]-frame.iloc[:,j]).mean(),boot[:,i]-boot[:,j],split,draws,seed))
    return pd.DataFrame(output)


def plots(points,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    labels = [*RUNS,*METHODS,'SFT frozen','B0b matched 6','B0b standard 7']
    colors = dict(zip(labels,[*plt.get_cmap('tab10').colors,'#555555']))
    test = points.loc[points.split.eq('test')]
    fig,ax = plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
    fig2,bx = plt.subplots(2,3,figsize=(13,7),layout='constrained')
    for axis,panels,decoder in zip(ax,bx,('beam','sample')):
        subsets = [(r,test.loc[test.run.eq(r)&test.decoder.eq(decoder)].sort_values('omega')) for r in (*RUNS,*METHODS)]
        subsets.append(('SFT frozen',test.loc[test.run.eq('frozen')&test.decoder.eq(decoder)]))
        if decoder=='beam':
            for key,grid in GRIDS.items():
                label = 'B0b '+key.replace('_',' ')
                subsets.append((label,test.loc[test.decoder.eq('rerank')&test.alpha.isin(grid)].sort_values('alpha')
                                .assign(omega=lambda x:1-x.alpha/8)))
        for name,subset in subsets:
            color = colors[name]
            style = '--' if name.startswith('B0b') else '-'
            axis.plot(subset.novelty,subset.ndcg,marker='o',ms=3,label=name,color=color,ls=style)
            for panel, metric, y in zip(panels,('coverage_at_10','ild','tail_ndcg'),
                                         ('Coverage@10','ILD@10','Tail NDCG@10')):
                if name=='SFT frozen':
                    panel.axhline(subset.iloc[0][metric],color=color,ls=':')
                else:
                    panel.plot(subset.omega,subset[metric],marker='o',ms=3,color=color,ls=style)
                panel.set(xlabel='ω',ylabel=y,title=f'{decoder.title()}-10 · {y}')
                panel.grid(alpha=.2)
        axis.set(xlabel='Novelty@10',ylabel='NDCG@10',title=decoder.title()+'-10')
        axis.grid(alpha=.2)
    handles, legend = ax[0].get_legend_handles_labels()
    fig.legend(handles,legend,loc='outside right center',fontsize=8)
    fig2.legend(handles,legend,loc='outside right center',fontsize=8)
    fig.savefig(out/'test_tradeoffs.png',dpi=180)
    fig2.savefig(out/'test_coverage_diversity.png',dpi=180)
    plt.close(fig)
    plt.close(fig2)


def focus_contrasts(pairs, out):
    """Keep the primary test contrasts in the requested direction."""
    import matplotlib.pyplot as plt

    r2, r3 = 'R2_vargrad_head', 'R3_vargrad_self'
    specs = [
        ('R4 − B0b matched 6', 'R4_vargrad_sastilt/beam', 'frozen/rerank', 'hv', 'matched_6'),
        ('R4 − B0b standard 7', 'R4_vargrad_sastilt/beam', 'frozen/rerank', 'hv', 'standard_7'),
        ('R2 − R3 · Beam', f'{r2}/beam', f'{r3}/beam', 'hv', 'matched_6'),
        ('R2 − R3 · Sample', f'{r2}/sample', f'{r3}/sample', 'hv', 'matched_6'),
        ('R2 − R3 · Beam', f'{r2}/beam', f'{r3}/beam', 'ild_grid_mean', 'matched_6'),
        ('R2 − R3 · Sample', f'{r2}/sample', f'{r3}/sample', 'ild_grid_mean', 'matched_6'),
    ]
    rows = []
    for label, left, right, metric, grid in specs:
        subset = pairs.loc[pairs.split.eq('test') & pairs.metric.eq(metric) & pairs.b0b_grid.eq(grid)]
        result = subset.loc[subset.left.eq(left) & subset.right.eq(right)]
        sign = 1
        if result.empty:
            result = subset.loc[subset.left.eq(right) & subset.right.eq(left)]
            sign = -1
        if len(result) != 1:
            raise ValueError(f'Expected one paired test contrast for {label} ({metric})')
        row = result.iloc[0].to_dict()
        if sign < 0:
            row.update(difference=-row['difference'], lower95=-row['upper95'], upper95=-row['lower95'])
        row.update(contrast=label, left=left, right=right)
        rows.append(row)
    focus = pd.DataFrame(rows)
    focus.to_csv(out/'focus_comparisons.csv',index=False)
    fig, axes = plt.subplots(1,2,figsize=(11,3.8),layout='constrained')
    for axis, (metric, label) in zip(axes, (('hv','Δ test HV'),('ild_grid_mean','Δ mean test ILD@10'))):
        subset = focus.loc[focus.metric.eq(metric)].reset_index(drop=True)
        axis.axvline(0,color='#787878',ls='--',lw=1)
        for i, row in subset.iterrows():
            color = '#11758C' if row.lower95 > 0 or row.upper95 < 0 else '#656B74'
            axis.hlines(i,row.lower95,row.upper95,color=color,lw=2.2)
            axis.scatter(row.difference,i,color=color,s=32,zorder=3)
        axis.set(yticks=range(len(subset)),yticklabels=subset.contrast,xlabel=label)
        axis.invert_yaxis()
        axis.grid(axis='x',alpha=.2)
    fig.suptitle('Paired test differences · 95% user-bootstrap intervals')
    fig.savefig(out/'paired_focus.png',dpi=180)
    plt.close(fig)
    return focus


def generate(root,baseline,features,out,draws=1000,seed=42):
    manifest = read(baseline/'manifest.json')
    digest = sha256_file(baseline/'manifest.json')
    if sha256_file(features) != manifest['output_sha256']['item_features.parquet']:
        raise ValueError('Wrong novelty artifact')
    novelty = np.r_[0.,pd.read_parquet(features).sort_values('item_id').novelty.to_numpy(np.float64)]
    points,pools = [],{}
    for split in SPLITS:
        rows,pools[split] = frozen_points(baseline,split,manifest,digest,novelty)
        points.extend(rows)
    previous,_ = collect_selected(baseline,METHODS,digest)
    points.extend(previous)
    points.extend(collect(root,digest))
    for p in points:
        audit_point(p,digest,manifest)
        items = pq.read_table(Path(p['directory'])/'recommendations.parquet',columns=['item_id'])['item_id'].to_numpy()
        if items.min() < 1 or items.max() >= len(novelty):
            raise ValueError('Out-of-catalog recommendation')
        p['coverage_at_10'] = len(np.unique(items))/(len(novelty)-1)
    out.mkdir(exist_ok=True,parents=True)
    offsets, stats, bootstrap, fronts = [], [], [], []
    for grid, alphas in GRIDS.items():
        subset = [p for p in points if p['decoder'] != 'rerank' or p['alpha'] in alphas]
        tmp = out/grid
        write_report(subset,tmp,pools=pools,bootstrap_draws=draws,seed=seed)
        offsets.append(pd.read_csv(tmp/'points.csv').assign(grid=grid))
        stats.append(pd.read_csv(tmp/'summary.csv').assign(b0b_grid=grid))
        pairs = pd.read_csv(tmp/'paired_bootstrap.csv')
        pairs = pairs.loc[pairs.left.str.startswith('R') & pairs.metric.isin(['hv','ild_grid_mean'])]
        bootstrap.append(pd.concat([pairs,extra_ild(subset,draws,seed)],ignore_index=True).assign(b0b_grid=grid))
        fronts.append(pd.read_csv(tmp/'front_extension.csv').assign(b0b_grid=grid))
    all_points = pd.concat(offsets,ignore_index=True)
    unique = all_points.drop_duplicates('directory').drop(columns='grid').rename(
        columns={'outside_fraction':'outside_beam100_share'})
    unique.to_csv(out/'unique_points.csv',index=False)
    direct = pd.concat(bootstrap,ignore_index=True).drop_duplicates()
    direct.to_csv(out/'paired_hv_ild.csv',index=False)
    extensions = pd.concat(fronts,ignore_index=True)
    extensions.loc[extensions.run.isin(RUNS)&extensions.baseline.eq('B0b')].to_csv(out/'front_extensions.csv',index=False)
    summary = pd.concat(stats,ignore_index=True)
    summary.to_csv(out/'grid_summary.csv',index=False)
    plots(unique,out)
    focus = focus_contrasts(direct,out)
    matched = summary.loc[summary.b0b_grid.eq('matched_6')]
    lines = ['# Beauty 2014 LOO · Full-backbone Pilot 2.2','',
             '## Main test comparisons','',
             '| Contrast | Metric | Difference | Paired 95% CI |',
             '|---|---|---:|---:|']
    for row in focus.itertuples():
        metric = 'HV' if row.metric == 'hv' else 'Mean ILD@10'
        lines.append(f'| {row.contrast} | {metric} | {row.difference:+.8f} | '
                     f'[{row.lower95:+.8f}, {row.upper95:+.8f}] |')
    main = focus.iloc[0]
    r23 = focus.iloc[2]
    statement = ('excludes zero on the positive side' if main.lower95 > 0
                 else 'does not establish a positive difference at the 95% level')
    r23_status = ('includes zero' if r23.lower95 <= 0 <= r23.upper95 else 'excludes zero')
    lines += ['', f'The R4-versus-B0b matched-grid Beam-10 HV interval {statement}. '
              f'The R2-versus-R3 Beam-10 HV interval {r23_status}. An interval containing zero '
              'does not establish equivalence.', '',
              '## Protocol','',
              'All six models start from the same Beauty LOO SFT initialization with a trainable TIGER backbone. '
              'Each run uses one training seed (43), batch 32, eight candidate items per history and 8,000 updates. '
              'The target combines eligible-normalized frozen SFT log-probabilities and a novelty tilt. '
              'R4 alone adds a SASRec relevance tilt. R2 and R3 share the full head conditioner and the VarGrad objective. '
              'R2 uses SASRec shortlist items and R3 uses frozen TIGER shortlist items. '
              'Validation selects a checkpoint by Beam-10 HV with Tail NDCG as a tie-break within 0.0001. '
              'The selected checkpoint is evaluated with Beam-10 and Sample-10 at the same six preferences. '
              'Novelty for evaluation is unchanged. The primary B0b comparison uses Beam-100 reranking with '
              'the matched six α values; standard seven is reported as a sensitivity check.', '',
              f'Each interval uses {draws:,} paired bootstrap resamples of the same 22,363 held-out users '
              f'(seed {seed}). Each resample recomputes point metrics and HV relative to (0, 0). '
              'The intervals capture user-sampling uncertainty conditional on these trained checkpoints. '
              'They do not estimate across-seed variability.', '',
              '## Metrics','',
             '| Method | Decoder | Validation HV | Test HV | Test ILD@10 |',
             '|---|---|---:|---:|---:|']
    for (run,dec),group in matched.groupby(['run','decoder'],sort=False):
        g = group.set_index('split')
        lines.append(f"| {run} | {dec} | {g.loc['validation','hv']:.8f} | {g.loc['test','hv']:.8f} | {g.loc['test','ild_grid_mean']:.6f} |")
    lines += ['', '[All operating points](unique_points.csv) · [Main contrasts](focus_comparisons.csv) · '
              '[All paired contrasts](paired_hv_ild.csv) · [Added HV over B0b](front_extensions.csv)','',
              '![Paired test differences](paired_focus.png)','',
              '![Test tradeoffs](test_tradeoffs.png)','',
              '![Coverage and diversity](test_coverage_diversity.png)']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('root','baseline','features','output'):
        p.add_argument('--'+name,required=True,type=Path)
    p.add_argument('--bootstrap-draws',type=int,default=1000)
    a = p.parse_args()
    generate(a.root.resolve(),a.baseline.resolve(),a.features.resolve(),a.output.resolve(),a.bootstrap_draws)
