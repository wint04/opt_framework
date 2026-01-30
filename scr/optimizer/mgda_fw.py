# MGDA + Frank-Wolfe weight solver
import torch
import utilities

def mgda_two_objectives(L_rec, L_fair, model, optimizer):
    # 1) Compute gradients for each loss separately
    optimizer.zero_grad()
    g_rec = torch.autograd.grad(L_rec, model.parameters(), retain_graph=True)
    g_rec_vec = utilities.grads_to_vec(g_rec)

    g_fair = torch.autograd.grad(L_fair, model.parameters(), retain_graph=True)
    g_fair_vec = utilities.grads_to_vec(g_fair)

    # 2) Compute norms and dot products
    g_rec_norm2 = (g_rec_vec ** 2).sum()
    g_fair_norm2 = (g_fair_vec ** 2).sum()
    g_dot = (g_rec_vec * g_fair_vec).sum()

    # 3) Closed-form alpha in [0, 1]
    denom = g_rec_norm2 + g_fair_norm2 - 2 * g_dot
    if denom.item() <= 1e-12:
        alpha = 0.5  # gradients almost identical
    else:
        alpha = ((g_fair_norm2 - g_dot) / denom).clamp(0.2, 0.8)

    # 4) Combined loss
    L_mgda = alpha * L_rec + (1 - alpha) * L_fair

    # 5) Backward + step
    optimizer.zero_grad()
    L_mgda.backward()
    optimizer.step()

    return alpha.item(), L_mgda.item()


def mgda_multi_objective(losses, model, optimizer, clamp_min=0.2, clamp_max=0.8):
    """
    losses: list of scalar losses [L1, L2, ..., Ln]
    model: PyTorch model
    optimizer: PyTorch optimizer

    Returns:
        alphas: list of MGDA weights (sum to 1)
        L_mgda: combined MGDA loss
    """

    # ---- 1) Compute gradient vectors for each objective ----
    grads = []
    optimizer.zero_grad()

    for L in losses:
        g = torch.autograd.grad(L, model.parameters(), retain_graph=True)
        g_vec = utilities.grads_to_vec(g)
        grads.append(g_vec)

    grads = torch.stack(grads)          # shape [n_obj, n_params]
    n_obj = grads.shape[0]

    # ---- 2) Solve MGDA using Frank–Wolfe ----
    # Start with uniform weights
    alphas = torch.ones(n_obj, device=grads.device) / n_obj

    # One FW step is usually enough for MGDA
    # Compute gradient of the norm wrt alphas
    G = grads                           # rename for clarity
    GG = G @ G.t()                      # Gram matrix

    # Find the descent direction: minimize alpha^T GG alpha
    # Equivalent to picking the objective with smallest diagonal entry
    # (standard MGDA heuristic)
    idx_min = torch.argmin(torch.diag(GG))

    # Move weight toward that objective
    new_alphas = torch.zeros_like(alphas)
    new_alphas[idx_min] = 1.0

    # Line search between alphas and new_alphas
    # alpha(t) = (1 - t)*alphas + t*new_alphas
    # Minimize || sum_i alpha_i g_i ||^2
    v = alphas - new_alphas
    a = (v @ GG @ v).item()
    b = (v @ GG @ alphas).item()

    if a < 1e-12:
        t = 0.0
    else:
        t = min(max(b / a, 0.0), 1.0)

    alphas = (1 - t) * alphas + t * new_alphas

    # Clamp for stability
    alphas = alphas.clamp(clamp_min, clamp_max)
    alphas = alphas / alphas.sum()      # normalize to sum to 1

    # ---- 3) Combined MGDA loss ----
    L_mgda = sum(a * L for a, L in zip(alphas, losses))

    # ---- 4) Backward + step ----
    optimizer.zero_grad()
    L_mgda.backward()
    optimizer.step()

    return alphas.detach().cpu().tolist(), L_mgda.item()

