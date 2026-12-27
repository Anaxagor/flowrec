"""Exact distribution diagnostics on a common eligible catalog."""
import torch


def entropy(x):
    return -torch.special.xlogy(x,x).sum(1)


def kl(x,y):
    # An uncovered positive atom gives +inf, including for KL(policy || teacher).
    return (torch.special.xlogy(x,x)-torch.special.xlogy(x,y)).sum(1)


def tv(x,y):
    return .5*(x-y).abs().sum(1)


def js(x,y):
    return entropy((x+y)*.5)-.5*(entropy(x)+entropy(y))


def distribution(q,p):
    hq,hp=entropy(q),entropy(p)
    out=p.masked_fill(q>0,0).sum(1)
    return dict(kl_q_pi=kl(q,p),kl_pi_q=kl(p,q),tv=tv(q,p),js=js(q,p),
                h_q=hq,h_pi=hp,effective_q=hq.exp(),effective_pi=hp.exp(),
                outside_support=out,reverse_infinite=(out>0).double())


def aggregate(x,trie,d):
    ids=trie.paths[d][1:].expand(len(x),-1)
    return x.new_zeros(len(x),len(trie.sizes[d])).scatter_add_(1,ids,x)


def change(first,second,trie):
    a=first.topk(10).indices
    b=second.topk(10).indices
    res=dict(tv=tv(first,second),js=js(first,second),
             turnover=1-(a[:,:,None]==b[:,None,:]).any(2).double().mean(1),
             top1_change=(a[:,0]!=b[:,0]).double())
    for d in range(len(trie.paths)-1):
        res[f"tv_sid{d+1}"]=tv(aggregate(first,trie,d),aggregate(second,trie,d))
    return res


def evaluate_ranking(top,features):
    gold,rel,nov,pop,tail,vec=features
    rows={}
    for k in (5,10,20):
        if k > top.size(1):
            break
        items=top[:,:k]
        hit=items==gold[:,None]
        ndcg=(hit / torch.arange(2,k+2,dtype=torch.float64,device=top.device).log2()).sum(1)
        ild=1-(vec[items].sum(1).square().sum(1)-k)/(k*(k-1))
        rows.update({f"{name}{k}":value for name,value in dict(
            ndcg=ndcg.mean(),hr=hit.any(1).double().mean(),tail_ndcg=ndcg[tail[gold]].mean(),
            novelty=nov[items].mean(),arp=pop[items].mean(),ild=ild.mean(),
            coverage=items.unique().numel()/len(pop),sasrec=rel.gather(1,items).mean()).items()})
    return rows


def avg(metrics):
    return {k:v.double().mean().item() if torch.is_tensor(v) else v for k,v in metrics.items()}


def prefix_stats(q,p,trie):
    out={}
    prev=0
    for d in range(len(trie.paths)):
        a,b=(aggregate(x,trie,d) for x in (q,p)) if d+1<len(trie.paths) else (q,p)
        cur=kl(a,b)
        out[f"kl_step{d+1}"]=cur-prev
        prev=cur
    return out


class CatalogMetrics:
    """Compute catalog metrics from the same ranked lists as HR/NDCG, without regenerating them."""

    @torch.inference_mode()
    def __init__(self, inputs, batches, ordered_users, device):
        teacher = inputs.teacher.eval().to(device)
        keys, states = [], []
        for batch in batches:
            ids = batch["history_item_ids"].to(device)
            mask = batch["history_mask"].to(device).bool()
            hidden = teacher._encode_history(ids, mask)
            last = torch.arange(ids.size(1), device=ids.device).masked_fill(~mask, -1).max(dim=1).values
            if (last < 0).any():
                raise ValueError("SASRec requires a nonempty history")
            states.append(hidden[torch.arange(ids.size(0), device=ids.device), last])
            keys.extend(str(inputs.dm.id2user[i]) for i in batch["user_ids"].flatten().tolist())
        index = {name: j for j, name in enumerate(keys)}
        if len(index) != len(keys) or set(ordered_users) != set(index) or len(ordered_users) != len(keys):
            raise ValueError("Teacher and ranking users differ or repeat")
        self.hidden = torch.cat(states)[[index[x] for x in ordered_users]]
        self.items = teacher.item_embedding.weight
        self.vec = torch.nn.functional.normalize(inputs.vectors.to(device).float(),dim=1)

    @torch.inference_mode()
    def score(self, top):
        if len(top) != len(self.hidden) or top.shape[1] < 5:
            raise ValueError("Ranking shape does not match the cohort")
        totals = {}
        for start in range(0,len(top),512):
            index = torch.as_tensor(top[start:start+512],device=self.hidden.device,dtype=torch.long)
            state = self.hidden[start:start+len(index)]
            rel = (self.items[index]*state[:,None]).sum(-1).double().sigmoid()
            vectors = self.vec[index].cumsum(1)
            for k in (5,10,20):
                if k > index.size(1):
                    break
                ild = 1 - (vectors[:,k-1].square().sum(1)-k)/(k*(k-1))
                for key,val in ((f"sasrec{k}",rel[:,:k].mean(1)),(f"ild{k}",ild)):
                    totals[key] = totals.get(key,0) + val.double().sum()
        return {key:float(value/len(top)) for key,value in totals.items()}
