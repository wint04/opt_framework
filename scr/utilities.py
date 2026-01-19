import torch
import logging
import os
import pandas as pd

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

def get_logger():
    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)

    fh = logging.FileHandler('data/output/logbook.log')
    fh.setLevel(logging.DEBUG)

    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    ch.setFormatter(formatter)
    fh.setFormatter(formatter)

    logger.addHandler(ch)
    logger.addHandler(fh)

    return logger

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


