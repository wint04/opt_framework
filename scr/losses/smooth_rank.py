# Smooth rank & SmoothDCG
import torch
import torch.nn.functional as F

def smooth_pairwise_rank(scores, tau=1.0):
    # scores: (n_items,) or (batch, n_items)
    # returns smooth rank approximations r_i ~ 1 + sum_j sigmoid((s_j - s_i)/tau)
    # We'll compute for batch shape
    s = scores
    if s.dim() == 1:
        s = s.unsqueeze(0)  # 1 x n
    diff = (s.unsqueeze(2) - s.unsqueeze(1))  # B x n x n, s_i - s_j
    # pairwise sigmoid: sigmoid((s_j - s_i)/tau) -> using negative diff
    P = torch.sigmoid(-diff / tau)  # B x n x n
    # rank = 1 + sum_j P_ij
    ranks = 1 + P.sum(dim=2)
    return ranks.squeeze(0) if ranks.size(0) == 1 else ranks  # same shape as s

def smooth_dcg(scores, gains, k=None, tau=1.0):
    # scores: (batch, n_items) predicted
    # gains: (batch, n_items) ground-truth relevance (binary or graded)
    # compute smooth DCG: sum_j gain_j / log2(rank_j + 1)
    ranks = smooth_pairwise_rank(scores, tau=tau)  # (batch, n)
    denom = torch.log2(ranks + 1.0)
    dcg = (gains / denom).sum(dim=1)   # per-user
    return dcg

def ndcg_smooth(scores, gains, k=None, tau=1.0):
    # normalize by ideal DCG (computed using sorted gains)
    # gains expected as binary or graded; compute ideal DCG per user
    if scores.dim() == 1:
        scores = scores.unsqueeze(0); gains = gains.unsqueeze(0)
    # ideal DCG
    if k is None:
        k = gains.size(1)
    topg, _ = torch.sort(gains, dim=1, descending=True)
    ideal_positions = torch.arange(1, gains.size(1) + 1, device=gains.device, dtype=gains.dtype)
    ideal_denom = torch.log2(ideal_positions + 1.0)
    ideal_dcg = (topg / ideal_denom).sum(dim=1).clamp_min(1e-8)
    dcg = smooth_dcg(scores, gains, k=k, tau=tau)
    return dcg / ideal_dcg
