import torch
from models.matrix_fact import MF
from losses.bpr import bpr_loss
from torch.utils.data import DataLoader
from data.dataset_loader import TravelDataset
from data.bpr_dataset import BPRDataset
import utilities
import copy
import evaluation
#import models.ngcf as ngcf
import losses.user_fairness as user_fairness_module
import losses.product_fairness as product_fairness_module
import losses.smooth_rank as smooth_rank
import optimizer.mgda_fw as mgda_optimizer

def run_training(logger, config):
    logger.info("Loading data from Dataset")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = TravelDataset()

    train_df = data.get_train_data()
    test_df = data.get_test_data()
    val_df = data.get_val_data()

    valid_items = data.get_valid_items()
    n_users, n_items = data.get_counts()

    # Load user → group mapping (needed for fairness)
    user_groups = data.get_user_groups()   # e.g., tensor of shape [n_users]
    user_groups_tensor = torch.zeros(n_users, dtype=torch.long) 
    for u, g in user_groups.items(): 
        user_groups_tensor[u] = g 
    user_groups_tensor = user_groups_tensor.to(device)

    item_groups = data.get_item_groups()   # dict: item_idx → group_id
    item_groups_tensor = torch.zeros(n_items, dtype=torch.long)
    for i, g in item_groups.items():
        item_groups_tensor[i] = g
    item_groups_tensor = item_groups_tensor.to(device)



    logger.info("Setting up BPR-Dataset and MF-Model")
    dataset = BPRDataset(train_df, valid_items, n_items)
    loader = DataLoader(dataset, batch_size=1024, shuffle=True, collate_fn=lambda x: tuple(zip(*x)))

    model = MF(n_users, n_items, dim=50).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)

    lambda_reg = 1e-3

    run_number = utilities.get_next_run_number()
    logger.info(f"Starting RUN {run_number}")

    # Settings
    eval_every = 5
    patience = 10
    no_improve = 0
    best_val_recall = -1
    best_state = None
    max_epochs = 500

    # Fairness config
    non_base_run = config["user_fairness"]["enabled"] or config["product_fairness"]["enabled"]

    fairness_weight = config["user_fairness"]["fairness_weight"] 
    user_fairness_k = config["user_fairness"]["fairness_k"] 
    user_fairness_tau = config["user_fairness"]["fairness_tau"] 
    user_fairness = config["user_fairness"]["enabled"]

    product_fairness_k = config["product_fairness"]["fairness_k"] 
    product_fairness_tau = config["product_fairness"]["fairness_tau"] 
    product_fairness = config["product_fairness"]["enabled"]

    logger.info("Starting Training:")
    for epoch in range(1, max_epochs + 1):
        model.train()
        total_loss = 0.0

        # -------------------------
        # 1. BPR TRAINING
        # -------------------------
        for users, pos_items, neg_items in loader:
            users = torch.tensor(users, dtype=torch.long, device=device)
            pos_items = torch.tensor(pos_items, dtype=torch.long, device=device)
            neg_items = torch.tensor(neg_items, dtype=torch.long, device=device)

            opt.zero_grad()

            pos_scores = model(users, pos_items)
            neg_scores = model(users, neg_items)

            loss = bpr_loss(
                pos_scores,
                neg_scores,
                model.user_emb(users),
                model.item_emb(pos_items),
                model.item_emb(neg_items),
                lambda_reg
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

        total_loss += loss.item()
        avg_loss = round(total_loss / len(loader), 3)
        
        if non_base_run:
            losses = []
            model.train()
            # Proxy rec loss: use ONE batch from loader (cheap)
            users, pos_items, neg_items = next(iter(loader))
            users = torch.tensor(users, dtype=torch.long, device=device)
            pos_items = torch.tensor(pos_items, dtype=torch.long, device=device)
            neg_items = torch.tensor(neg_items, dtype=torch.long, device=device)

            pos_scores = model(users, pos_items)
            neg_scores = model(users, neg_items)

            L_rec = bpr_loss(
                pos_scores,
                neg_scores,
                model.user_emb(users),
                model.item_emb(pos_items),
                model.item_emb(neg_items),
                lambda_reg
            )
            losses.append(L_rec)
            # -------------------------
            # 2. FAIRNESS STEP (once per epoch)
            # -------------------------
            if user_fairness:
                model.train()
                # # a) Proxy rec loss: use ONE batch from loader (cheap)
                # users, pos_items, neg_items = next(iter(loader))
                # users = torch.tensor(users, dtype=torch.long, device=device)
                # pos_items = torch.tensor(pos_items, dtype=torch.long, device=device)
                # neg_items = torch.tensor(neg_items, dtype=torch.long, device=device)

                # pos_scores = model(users, pos_items)
                # neg_scores = model(users, neg_items)

                # L_rec = bpr_loss(
                #     pos_scores,
                #     neg_scores,
                #     model.user_emb(users),
                #     model.item_emb(pos_items),
                #     model.item_emb(neg_items),
                #     lambda_reg
                # )

                # b) Fairness loss on ALL users (or a subset)
                all_users = torch.arange(n_users, device=device)
                ndcg_values = smooth_rank.smooth_ndcg(
                    model=model,
                    users=all_users,
                    train_df=train_df,
                    n_items=n_items,
                    device=device,
                    k=user_fairness_k,
                    tau=user_fairness_tau
                )

                group_satisfaction = user_fairness_module.compute_group_satisfaction(
                    ndcg_values,
                    user_groups_tensor
                )
                L_user_fair = user_fairness_module.consumer_fairness_loss(group_satisfaction)
                losses.append(L_user_fair)
                # alpha, L_mgda_val = mgda_optimizer.mgda_two_objectives(L_rec, L_fair, model, opt)
                # logger.debug(f"Epoch {epoch}: MGDA alpha={alpha:.3f}, L_rec={L_rec.item():.4f}, L_fair={L_fair.item():.4f}")

            if product_fairness:
                model.train()

                # # a) Proxy rec loss: use ONE batch from loader (cheap)
                # users, pos_items, neg_items = next(iter(loader))
                # users = torch.tensor(users, dtype=torch.long, device=device)
                # pos_items = torch.tensor(pos_items, dtype=torch.long, device=device)
                # neg_items = torch.tensor(neg_items, dtype=torch.long, device=device)

                # pos_scores = model(users, pos_items)
                # neg_scores = model(users, neg_items)

                # L_rec = bpr_loss(
                #     pos_scores,
                #     neg_scores,
                #     model.user_emb(users),
                #     model.item_emb(pos_items),
                #     model.item_emb(neg_items),
                #     lambda_reg
                # )

                # b) Fairness loss on ALL items (or a subset)
                all_users = torch.arange(n_users, device=device)
                all_items = torch.arange(n_items, device=device)

                exposure_values = product_fairness_module.compute_smooth_exposure(
                    model=model,
                    users=all_users,
                    all_items=all_items,
                    tau=product_fairness_tau,
                    device=device
                )

                group_exposure = product_fairness_module.compute_group_exposure(
                    exposure_values,
                    item_groups_tensor
                )

                L_prod_fair = product_fairness_module.producer_fairness_loss(group_exposure)
                losses.append(L_prod_fair)

                # alpha_prod, L_mgda_prod = mgda_optimizer.mgda_two_objectives(
                #     L_rec, L_prod_fair, model, opt
                # )
            alphas, L_mgda = mgda_optimizer.mgda_multi_objective(losses, model, opt)
            logger.debug(
                f"Epoch {epoch}: MGDA user_alpha={alphas[0]:.3f}, "
                f"MGDA prod_alpha={alphas[1]:.3f}, "
                f"L_rec={L_rec.item():.4f}, L_fair={L_user_fair.item():.4f}, L_prod_fair={L_prod_fair.item():.4f}"
            )


        # EVALUATION
        if epoch % eval_every == 0:
            val_recall, val_ndcg, val_fairness_gap_user, val_fairness_gap_prod = evaluation.evaluate_model(
                model,
                train_df,
                val_df,
                n_items,
                user_groups,
                item_groups,
                device=device,
                k=20
            )

            utilities.save_epoch_result(run_number, epoch, avg_loss, val_recall, val_ndcg, val_fairness_gap_user, val_fairness_gap_prod)
            logger.info(
                f"Epoch {epoch:03d} | Loss={avg_loss:.4f} | "
                f"Val Recall@20={val_recall:.4f} | Val NDCG@20={val_ndcg:.4f} | Val Fairness_Gap_User={val_fairness_gap_user:.4f} | Val Fairness_Gap_Prod={val_fairness_gap_prod:.4f}"
            )
            last_epoch = epoch

            if val_recall > best_val_recall:
                best_val_recall = val_recall
                no_improve = 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                no_improve += 1

            if no_improve >= patience:
                logger.info("Early stopping triggered")
                break

    model.load_state_dict(best_state) #load best model

    logger.info(f"Final Test Evaluation")
    test_recall, test_ndcg, test_fairness_gap_user, test_fairness_gap_prod = evaluation.evaluate_model(
        model,
        train_df,
        test_df,
        n_items,
        user_groups,
        item_groups,
        device=device,
        k=20
    )

    utilities.save_run_result(run_number, last_epoch, avg_loss, test_recall, test_ndcg, test_fairness_gap_user, test_fairness_gap_prod)
    utilities.save_run_info(run_number, True, user_fairness, last_epoch, avg_loss, test_recall, test_ndcg, test_fairness_gap_user, test_fairness_gap_prod)
    logger.info(
        f"FINAL TEST RESULTS | Recall@20={test_recall:.4f} | NDCG@20={test_ndcg:.4f} | Val Fairness_Gap_User={test_fairness_gap_user:.4f} | Val Fairness_Gap_Prod={test_fairness_gap_prod:.4f}"
    )

    return test_recall, test_ndcg



if __name__ == "__main__":
    logger = utilities.get_logger()
    config = utilities.load_config()
    run_training(logger, config)
