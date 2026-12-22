"""Pairwise geometric targets for verified-only Beauty 2014. Labels stay outside generation."""
import pandas as pd
import torch

from flowrec.ft_methods.gflow.factorized_cache import hierarchical_similarity_rows
from flowrec.rewards.similarity import SimilarityRewardConfig, SimilarityRewardModel, load_rqvae_codebooks
from flowrec.rewards.interaction import InteractionRewardConfig
from scripts.beauty_conditional.train import eligible_mask

PAIRS = ("sasrec_similarity", "similarity_interaction", "interaction_sasrec")


class BeautyRewards:
    def __init__(self, inputs, root, device):
        path = root / "inputs/beauty"
        verified = pd.read_parquet(path / "raw/reviews_beauty_2014.parquet", columns=["verified"]).verified
        events = inputs.dm.interactions
        if verified.isna().any() or not verified.all() or events.duplicated(["user_id", "item_id"]).any():
            raise ValueError("This fast interaction lookup requires all verified, unique user-item pairs")
        self.ic = InteractionRewardConfig(dataset="amazon")
        self.tokens = inputs.tokens.to(device)
        sim = SimilarityRewardModel(SimilarityRewardConfig(mode="hierarchical", level_stride=256),
                                    codebooks=load_rqvae_codebooks(path / "rqvae/model.pt"))
        self.dist = sim.code_dist.to(device)
        dims = (len(inputs.dm.id2user), int(events.position.max()) + 1)
        ids = torch.zeros(dims, dtype=torch.long)
        times = torch.full_like(ids, torch.iinfo(torch.long).max)
        loc = (events.user_id.to_numpy(), events.position.to_numpy())
        ids[loc] = torch.tensor(events.item_id.to_numpy(), dtype=torch.long)
        times[loc] = torch.tensor(events.timestamp.to_numpy(), dtype=torch.long)
        self.ids, self.times = ids.to(device), times.to(device)

    @torch.no_grad()
    def components(self, batch, scores, names):
        out = {}
        if "sasrec" in names:
            out["sasrec"] = scores.double().sigmoid().clamp_min(1e-6)
        if "similarity" in names:
            out["similarity"] = hierarchical_similarity_rows(
                batch["target_token_ids"], self.tokens, self.dist, token_offset=1,
                level_stride=256, chunk_rows=512).clamp_min(1e-6)
        if "interaction" in names:
            # Positive history before t is the only evidence on this split. No target boost.
            user = batch["user_ids"].reshape(-1)
            past = self.times[user] < batch["target_timestamps"].reshape(-1, 1)
            prev = self.ids[user].masked_fill(~past, 0)
            r = scores.new_full((len(user), scores.shape[1]+1), self.ic.unobserved_reward)
            r.scatter_(1, prev, self.ic.positive_history_reward)
            out["interaction"] = r[:, 1:]
        return out

    def target(self, pair, batch, scores, history, omega):
        left, right = pair.split("_")
        factors = self.components(batch, scores, (left, right))
        w = omega.double().reshape(-1, 1)
        value = w * factors[left].double().log() + (1-w) * factors[right].double().log()
        allowed = eligible_mask(history, scores.shape[1])
        return (8 * value).masked_fill(~allowed, -torch.inf).softmax(1)
