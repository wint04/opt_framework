import torch
from models.matrix_fact import MF
from losses.bpr import bpr_loss
from evaluation import recall_at_k, ndcg_at_k
from torch.utils.data import DataLoader
from tqdm import tqdm
from data.dataset_loader import TravelDataset
from data.bpr_dataset import BPRDataset
import os
import pandas as pd
import numpy as np
import utilities


def save_epoch_result(run_number, epoch, loss, recall, ndcg, path="data/output/results.csv"):
    run_id = f"{run_number}.{epoch}"

    new_row = {
        "run_id": run_id,
        "run_number": run_number,
        "epoch": epoch,
        "loss": loss,
        "recall10": recall,
        "ndcg10": ndcg
    }

    if os.path.isfile(path):
        df = pd.read_csv(path)
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    else:
        df = pd.DataFrame([new_row])

    df.to_csv(path, index=False)

def save_run_result(run_number, total_epochs, last_loss, best_recall, best_ndcg, path="data/output/end_results.csv"):

    new_row = {
        "run_number": run_number,
        "epochs": total_epochs,
        "loss": last_loss,
        "recall10": best_recall,
        "ndcg10": best_ndcg
    }

    if os.path.isfile(path):
        df = pd.read_csv(path)
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    else:
        df = pd.DataFrame([new_row])

    df.to_csv(path, index=False)

def get_next_run_number(path="data/output/results.csv"):
    if not os.path.isfile(path):
        return 1

    df = pd.read_csv(path)
    if len(df) == 0:
        return 1

    return int(df["run_number"].max()) + 1


def evaluate_model(model, train_df, test_df, n_items, device="cpu", k=20):
    """
    Evaluate Recall@k and NDCG@k for all users at the user level.
    """
    model.eval()
    
    train_user_items = train_df.groupby("user_idx")["item_idx"].apply(set).to_dict()
    test_user_items = test_df.groupby("user_idx")["item_idx"].apply(set).to_dict()
    
    users = list(test_user_items.keys())
    user_tensor = torch.tensor(users, dtype=torch.long, device=device)
    
    user_vecs = model.user_emb(user_tensor)       # (num_users, dim)
    all_items = model.item_emb.weight            # (n_items, dim)
    scores = user_vecs @ all_items.t()           # (num_users, n_items)
    
    recalls = []
    ndcgs = []
    
    for i, user in enumerate(users):
        user_scores = scores[i].clone()
        seen_items = train_user_items.get(user, set())
        if seen_items:
            user_scores[list(seen_items)] = -np.inf
        topk_items = torch.topk(user_scores, k=k).indices.cpu().numpy()
        gt_items = test_user_items[user]
        
        # Recall@k
        hits = sum([1 for item in gt_items if item in topk_items])
        recall = hits / len(gt_items)
        recalls.append(recall)
        
        # NDCG@k
        dcg = 0.0
        for rank, item in enumerate(topk_items):
            if item in gt_items:
                dcg += 1.0 / np.log2(rank + 2)

        idcg = sum([1.0 / np.log2(i + 2) for i in range(min(len(gt_items), k))])
        ndcg = dcg / idcg if idcg > 0 else 0.0
        ndcgs.append(ndcg)
    
    return float(np.mean(recalls)), float(np.mean(ndcgs))


def baseline(logger):
    logger.info("Loading data from Dataset")
    data = TravelDataset()
    train_df = data.get_train_data()
    test_df = data.get_test_data()
    n_users, n_items = data.get_counts()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    logger.info("Setting up BPR-Dataset and MF-Model")
    dataset = BPRDataset(train_df, n_items, n_negatives=5)
    loader = DataLoader(dataset, batch_size=512, shuffle=True)

    model = MF(n_users, n_items, dim=256).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)


    run_number = get_next_run_number()
    logger.info(f"Starting RUN {run_number}")

    # Settings:
    patience = 15
    best_ndcg = -1
    best_recall = -1
    last_loss = 1
    epochs_no_improve = 0
    max_epochs = 50
    total_epochs = 50

    logger.info("Starting Training:")
    for epoch in range(1, max_epochs + 1):
        model.train()
        total_loss = 0

        for user, pos, neg in loader:
            users = user.view(-1).to(device)
            pos_items = pos.view(-1).to(device)
            neg_items = neg.view(-1).to(device)

            opt.zero_grad()
            pos_scores = model(users, pos_items)
            neg_scores = model(users, neg_items)

            loss = bpr_loss(pos_scores, neg_scores)
            loss.backward()
            opt.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(loader)

        recall, ndcg = evaluate_model(model, train_df, test_df, n_items, device=device, k=20)

        last_loss = avg_loss

        if recall > best_recall:
            best_recall = recall

        save_epoch_result(run_number, epoch, avg_loss, recall, ndcg)

        logger.info(f"Epoch {epoch:02d} | Loss={avg_loss:.4f} | Recall@10={recall:.4f} | NDCG@10={ndcg:.4f}")

        if ndcg > best_ndcg:
            best_ndcg = ndcg
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= patience:
            logger.info(f"\nEarly stopping triggered at epoch {epoch}")
            total_epochs = epoch
            break

    save_run_result(run_number, total_epochs, last_loss, best_recall, best_ndcg)
    logger.info(f"FINAL RESULTS: Run_Num - {run_number}, Best Recall@10 - {best_recall:.4f}, Best NDCG@10:   {best_ndcg:.4f}")
    print("\n======= FINAL RESULTS =======")
    print(f"Best NDCG@10:   {best_ndcg:.4f}")
    print(f"Best Recall@10: {best_recall:.4f}")
    print(f"Run number:     {run_number}")


if __name__ == "__main__":
    logger = utilities.get_logger()
    baseline(logger)
