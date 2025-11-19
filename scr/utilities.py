import torch

def params_to_vector(params):
    vecs = []
    for p in params:
        vecs.append(p.grad.detach().view(-1) if p.grad is not None else p.new_zeros(p.numel()))
    return torch.cat(vecs)

def zero_grads(params):
    for p in params:
        if p.grad is not None:
            p.grad.detach_()
            p.grad.zero_()
