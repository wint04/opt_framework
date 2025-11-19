import torch
import torch.nn.functional as F

def bpr_loss(pos_scores, neg_scores):
    # Both are (batch,)
    return -F.logsigmoid(pos_scores - neg_scores).mean()
