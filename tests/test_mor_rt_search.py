import torch

from scripts.beauty_conditional.train import EligibleTrie
from scripts.mor_amazon.rt_search import exact_beam


def test_sum_can_prune_best_leaf():
    trie = EligibleTrie(torch.tensor([[1, 1], [1, 2], [2, 1], [2, 2]]), 'cpu')
    weights = torch.tensor([[30., 30., 39., 1.], [0., 0., 39., 1.]]).log()
    top, beam, retained, mass = exact_beam(weights, trie, k=1)
    assert top.tolist() == [[3], [3]]
    assert beam.tolist() == [[1], [3]]
    assert [r.tolist() for r in retained] == [[0., 1.], [0., 1.]]
    torch.testing.assert_close(mass, torch.tensor([.39, .975], dtype=torch.double))


def test_pruning_matches_independent_prefix_enumeration():
    ids = torch.cartesian_prod(torch.arange(1, 7), torch.arange(1, 6), torch.arange(1, 4))
    rng = torch.Generator().manual_seed(7)
    ids = ids[torch.randperm(len(ids), generator=rng)]
    lp = torch.randn((8, len(ids)), generator=rng, dtype=torch.double)
    lp[:, ::6] = -torch.inf
    top, beam, kept, _ = exact_beam(lp, EligibleTrie(ids, 'cpu'), k=4)
    for b, row in enumerate(lp.exp()):
        candidates = [i for i in range(len(row)) if row[i] > 0]
        truth = sorted(candidates, key=lambda i: -row[i].item())[:4]
        assert top[b].tolist() == [i+1 for i in truth]
        for depth in (1, 2, 3):
            groups = {}
            for i in candidates:
                groups.setdefault(tuple(ids[i, :depth].tolist()), []).append(i)
            best = sorted(groups, key=lambda g: -row[groups[g]].sum().item())[:4]
            candidates = [i for g in best for i in groups[g]]
            assert kept[depth-1][b] == len(set(candidates) & set(truth))/4
        assert beam[b].tolist() == [i+1 for i in candidates]
