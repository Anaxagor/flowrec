import torch

from .objectives import path_loss, weighted_sft


def exploration(logits, valid, epsilon):
    if not 0 <= epsilon <= 1 or not valid.any(-1).all():
        raise ValueError("Invalid exploration probability or no eligible action")
    p = logits.masked_fill(~valid, -torch.inf).softmax(-1)
    return (1-epsilon)*p + epsilon*valid.float()/valid.sum(-1, keepdim=True)


@torch.no_grad()
def policy_paths(model, trie, batch, history, generator, draws=3, epsilon=.1):
    """Sample each action independently across paths. No exploration term enters path_loss."""
    encoded = model.encoded_batch(batch) if hasattr(model, "encoded_batch") else model.cache_history_encoding(batch)
    parents = history.new_zeros((len(history), draws))
    paths = history.new_zeros((*parents.shape, len(trie.edges)))
    for d in range(len(trie.edges)):
        logits = model.candidate_token_logits(encoded, candidate_token_ids=paths[:, :, :d+1])[:, :, -1]
        tokens, children, valid = trie.branches(d, parents, history)
        p = exploration(logits.gather(-1, tokens), valid, epsilon)
        choice = torch.multinomial(p.flatten(0, 1), 1, generator=generator).view(*parents.shape, 1)
        parents = children.gather(-1, choice).squeeze(-1)
        paths[:, :, d] = tokens.gather(-1, choice).squeeze(-1)
    return trie.leaf_items[parents]


def auxiliary_only(model, trie, batch, items, hist, q, method, check):
    ids = batch["target_token_ids"]
    paths = torch.cat((ids[:, None], trie.tokens[items]), dim=1)
    logits = model.candidate_token_logits(batch, candidate_token_ids=paths)
    sft = weighted_sft(logits[:, 0], ids, batch["target_token_mask"], logits.new_ones(len(ids)))
    return sft, path_loss(trie, logits[:, 1:], items, hist, q, method, check)
