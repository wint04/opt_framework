import torch
import torch.nn.functional as F

def bpr_loss_old(pos_scores, neg_scores):
    return -F.logsigmoid(pos_scores - neg_scores).mean()

def bpr_loss(pos_scores, neg_scores, user_emb, pos_emb, neg_emb, lambda_reg):
    reg = (
        user_emb.norm(dim=1).pow(2) +
        pos_emb.norm(dim=1).pow(2) +
        neg_emb.norm(dim=1).pow(2)
    ).mean()

    return -F.logsigmoid(pos_scores - neg_scores).mean() + lambda_reg * reg