# stochastic ranking + exposure
import torch
import torch.nn.functional as F

def sample_gumbel(shape, device='cpu', eps=1e-9):
    u = torch.rand(shape, device=device)
    return -torch.log(-torch.log(u + eps) + eps)

def plackett_luce_sample(scores, k, device=None):
    # scores: (batch, n_items) raw scores (logits)
    # sample a top-k permutation per row using Gumbel trick
    # returns indices of top-k sampled items (batch, k)
    g = sample_gumbel(scores.shape, device=scores.device)
    noisy = scores + g
    topk = torch.topk(noisy, k=k, dim=1).indices
    return topk

def expected_exposure_from_scores(scores, k, patience=1.0, tau=1.0):
    # approximate expected position-based exposure using Plackett-Luce + soft ranks
    # For a differentiable estimate: add Gumbel noise, compute smooth ranks from noisy scores
    # returns exposure per item-group or per item (batch-aggregated)
    # Here we'll return average exposure per item (global, across batch)
    g = sample_gumbel(scores.shape, device=scores.device)
    noisy = (scores + g) / tau  # scale
    # compute soft ranks via pairwise sigmoid on noisy scores
    diff = (noisy.unsqueeze(2) - noisy.unsqueeze(1))  # B x n x n
    P = torch.sigmoid(-diff)  # B x n x n
    ranks = 1 + P.sum(dim=2)  # soft rank
    # position exposure model: exposure(pos) = 1 / log2(pos + 1) optionally weighted by patience
    exposure_pos = 1.0 / torch.log2(ranks + 1.0)  # B x n
    # For top-k truncation effect, you can zero-out after k if desired (approx)
    return exposure_pos  # per user; aggregate across batch later
