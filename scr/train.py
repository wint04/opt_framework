import torch
from models.matrix_fact import MF
from scr.losses.bpr import bpr_loss
from losses.smooth_rank import ndcg_smooth
from losses.plackett_luce import expected_exposure_from_scores
from losses.producer_fairness import producer_exposure_loss
from losses.item_score import item_score_loss
from optimizer.mgda_fw import mgda_fw_solve
from utilities import params_to_vector, zero_grads

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# instantiate model
model = MF(n_users, n_items, dim=64).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(epochs):
    for batch in dataloader:   # batch yields user_ids, pos_item_ids, neg_item_ids, candidate_pool, group info, gains
        user_ids = batch['user_ids'].to(device)
        pos_ids = batch['pos_ids'].to(device)
        neg_ids = batch['neg_ids'].to(device)
        candidate_items = batch['cand_items'].to(device)  # (B, n_cand)
        user_groups = batch['user_groups']  # for consumer fairness
        item_groups = batch['item_groups'].to(device)
        gains = batch['gains'].to(device)  # (B, n_cand) binary relevance

        # build scores for candidate items
        scores = model.all_scores(user_ids)   # (B, n_items) - may mask to candidate_items

        # accuracy loss (BPR) over positive/negative pairs
        pos_scores = model(user_ids, pos_ids)
        neg_scores = model(user_ids, neg_ids)
        loss_acc = bpr_loss(pos_scores, neg_scores)

        # consumer fairness loss: compute per-group NDGCs and squared disparities
        # compute ndcg per user on candidate pool
        cand_scores = scores[:, candidate_items[0]] if candidate_items.dim()==2 else scores  # adapt as needed
        ndcgs = ndcg_smooth(cand_scores, gains, tau=0.5)   # per-user ndcg
        # compute per-group average ndcg and squared differences -> implement helper
        # (skipping explicit code for brevity) -> loss_consumer
        loss_consumer = compute_consumer_disparity(ndcgs, user_groups)

        # producer fairness
        loss_producer = producer_exposure_loss(scores, item_groups, gains, k=10, tau=1.0)

        # item score loss (option B: embedding norm)
        loss_item_score = item_score_loss(item_embeddings=model.item_emb.weight)

        losses = [loss_acc, loss_consumer, loss_producer, loss_item_score]

        # Compute per-loss gradients (flattened)
        params = [p for p in model.parameters() if p.requires_grad]
        zero_grads(params)
        grad_list = []
        for L in losses:
            optimizer.zero_grad(set_to_none=True)
            # compute grads of L w.r.t params
            grads = torch.autograd.grad(L, params, retain_graph=True, create_graph=False)
            # temporarily stash grads in params' .grad to use params_to_vector helper
            for p, g in zip(params, grads):
                p.grad = g
            grad_vec = params_to_vector(params).detach()
            grad_list.append(grad_vec)
            # clear grads from params
            for p in params:
                p.grad = None

        # Solve for alphas
        alphas = mgda_fw_solve(grad_list)  # torch tensor (4,)

        # Compute final weighted loss and update
        final_loss = sum(a * l for a, l in zip(alphas, losses))
        optimizer.zero_grad()
        final_loss.backward()
        optimizer.step()
