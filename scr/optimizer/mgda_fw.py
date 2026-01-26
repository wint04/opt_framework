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

