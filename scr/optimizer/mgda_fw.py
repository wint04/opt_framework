# MGDA + Frank-Wolfe weight solver
import torch

def mgda_fw_solve(grad_list, max_iters=50, tol=1e-6):
    """
    grad_list: list of flattened gradient vectors [g1, g2, ...], each tensor (D,)
    returns alphas tensor (num_losses,)
    Minimizes 0.5 || sum_i alpha_i * g_i ||^2  s.t. alpha >=0, sum alpha = 1
    Uses Frank-Wolfe with simple linear oracle (choose best vertex).
    """
    G = torch.stack(grad_list, dim=1)  # D x M
    M = G.size(1)
    # initialize alpha uniform
    alpha = torch.ones(M, device=G.device) / M
    def objective(a):
        v = G @ a  # D
        return 0.5 * (v.dot(v))
    prev = objective(alpha)
    for it in range(max_iters):
        grad_a = G.t() @ (G @ alpha)  # M vector = d/da objective
        # linear oracle: s = argmin_{s in simplex} <s, grad_a> -> pick unit vector at index argmin grad_a
        idx = torch.argmin(grad_a).item()
        s = torch.zeros_like(alpha); s[idx] = 1.0
        # compute step-size via line search: minimize f(alpha + gamma*(s-alpha)), gamma in [0,1]
        # analytic: gamma = - ( (G*(alpha - s))^T (G*alpha) ) / || G*(alpha - s) ||^2
        d = s - alpha
        Gd = G @ d
        numerator = (G @ alpha).dot(Gd)
        denom = Gd.dot(Gd).clamp_min(1e-12)
        gamma = (-numerator / denom).clamp(0.0, 1.0)
        alpha = alpha + gamma * d
        cur = objective(alpha)
        if torch.abs(prev - cur) < tol:
            break
        prev = cur
    return alpha.detach()
