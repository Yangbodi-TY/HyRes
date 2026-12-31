from __future__ import annotations
import os
import json
import copy
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from Data_Process import process_data
from model import DrugSynergyModel
from utils import prepare_retrieval_data, build_fold_hypergraph, seed_everything
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc
import argparse


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray):
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    return {
        "AUC": float(roc_auc_score(y_true, y_prob)),
        "AUPR": float(auc(recall, precision))
    }

def evaluate_split(model, enc, fold_data, split, retrieval_data=None, batch_size=2048, return_predictions=True):
    edges = getattr(fold_data, f"{split}_edges")
    labels = getattr(fold_data, f"{split}_labels")

    logits_all = []
    loss_sum = 0.0

    with torch.no_grad():
        for start in range(0, len(edges), batch_size):
            end = min(start + batch_size, len(edges))
            batch_edges = edges[start:end]
            batch_labels = labels[start:end]

            group_ids = None
            query_train_ids = None

            if retrieval_data is not None:
                group_ids = retrieval_data[split][start:end]

                # train 评估也必须排除自己的历史记录
                if split == "train":
                    query_train_ids = torch.arange(start, end, device=edges.device, dtype=torch.long)

            logits = model.predict_logits(enc=enc, query_edges=batch_edges, retrieval_data=retrieval_data, group_ids=group_ids, query_train_ids=query_train_ids)

            loss_sum += F.binary_cross_entropy_with_logits(logits, batch_labels, reduction="sum").item()
            logits_all.append(logits)

    logits = torch.cat(logits_all)
    probs = torch.sigmoid(logits)

    y_true = labels.detach().cpu().numpy().astype(int)
    y_prob = probs.detach().cpu().numpy()
    metrics = compute_metrics(y_true, y_prob)

    pred_df = None
    if return_predictions:
        edge_np = edges.detach().cpu().numpy()
        pred_df = pd.DataFrame({
            "drug_i": edge_np[:, 0],
            "drug_j": edge_np[:, 1],
            "cell_id": edge_np[:, 2],
            "label": y_true,
            "logit": logits.detach().cpu().numpy(),
            "prob": y_prob,
        })

    return metrics, pred_df, loss_sum / len(edges)

def parse_options(*modes):

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="ALMANAC",choices=["ALMANAC", "ONEIL"])
    parser.add_argument("--split", default="random", choices=["random", "drug_pair", "cell_line"])
    parser.add_argument("--mode", default=modes[0], choices=modes)
    parser.add_argument("--ablation", default="full", choices=["full", "no_dd", "no_dc", "no_dd_dc", "no_score"])
    opts = parser.parse_args()

    # 消融实验只训练检索模块和进行可学习融合
    if opts.ablation != "full" and opts.mode not in ("retrieval_only", "learn"):
        parser.error("Ablations only support retrieval_only and learn.")

    # 新样本预测使用随机划分
    if opts.mode == "novel" and (opts.dataset != "ALMANAC" or opts.split != "random"):
        parser.error("Novel prediction requires ALMANAC and random split.")

    # 消融实验子目录
    opts.subdir = ("" if opts.ablation == "full"else os.path.join("ablations", opts.ablation))
    return opts

if __name__ == "__main__":

    opts = parse_options("retrieval_only", "hypergraph_only")
    dataset_name = opts.dataset
    split_name = opts.split
    mode = opts.mode

    hypergraph_lr = 1e-4   
    retrieval_lr = 5e-5  
    epochs = 600
    patience = 50
    train_batch_size = 2048
    eval_batch_size = 2048
    hidden_dim = 128
    num_layers = 2
    dropout = 0.1
    weight_decay = 5e-4
    seed = 0   
    device = "cuda" if torch.cuda.is_available() else "cpu"

    seed_everything(seed) 
    project_root = os.path.dirname(os.path.abspath(__file__))  #   确定当前目录
    run_dir = os.path.join(project_root, "result", f"seed_{seed}",dataset_name, split_name, opts.subdir, mode)
    os.makedirs(run_dir, exist_ok=True)


    print("=" * 120)
    print("[1/3] Loading data ...")
    data = process_data(dataset=dataset_name, split_name=split_name)
    smiles_feat = torch.tensor(data["smiles_feat"], dtype=torch.float32, device=device)
    cell_feat = torch.tensor(data["cell_feat"], dtype=torch.float32, device=device)
    num_nodes = smiles_feat.size(0) + cell_feat.size(0)

    print("=" * 120)
    print("[2/3] Training folds ...")
    rows = []

    for fold_idx in sorted(data["folds"].keys()):
        print("=" * 120)
        print(f"Start Fold {fold_idx}")
        seed_everything(seed)
        fold_data = data["folds"][fold_idx]
        if mode == "hypergraph_only":
            hypergraph = build_fold_hypergraph(fold_data=fold_data, num_nodes=num_nodes, device=device)
            retrieval_raw = None
        else:
            retrieval_raw = prepare_retrieval_data(fold_data)
            hypergraph = None
        model = DrugSynergyModel(smiles_in_dim=smiles_feat.size(1), cell_in_dim=cell_feat.size(1), hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout,mode=mode,ablation=opts.ablation).to(device)

        fold_dir = os.path.join(run_dir, f"fold_{fold_idx}")
        os.makedirs(fold_dir, exist_ok=True)
        fold_data = copy.copy(fold_data)
        
        # 数据转 tensor
        for split in ("train", "valid", "test"):
            for name, dtype in (("edges", torch.long), ("labels", torch.float32)):
                key = f"{split}_{name}"
                value = getattr(fold_data, key)
                setattr(fold_data, key, torch.as_tensor(value, dtype=dtype, device=device))
        
        retrieval_data = None
        # 数据转 tensor
        if retrieval_raw is not None:
            retrieval_data = {
                key: torch.as_tensor(
                    value,
                    device=device,
                    dtype=torch.float32
                    if key in ("record_score", "score_mean", "score_std")
                    else torch.long,
                )
                for key, value in retrieval_raw.items()
            }
        lr = (hypergraph_lr if mode == "hypergraph_only" else retrieval_lr)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        
        train_edges = fold_data.train_edges
        train_labels = fold_data.train_labels
        num_train_samples = len(train_edges)

        best_state = None
        best_epoch = -1
        best_valid_auc = -float("inf")
        best_valid_aupr = 0.0
        patience_counter = 0
        training_log = []
        
        # Training
        for epoch in range(1, epochs + 1):

            model.train()
            order = torch.randperm(num_train_samples, device=device)
            train_loss_sum = 0.0

            for start in range(0, num_train_samples, train_batch_size):

                batch_ids = order[start:start +  train_batch_size]
                batch_edges = train_edges[batch_ids]
                batch_labels = train_labels[batch_ids]

                group_ids = None
                query_train_ids = None

                if retrieval_data is not None:
                    group_ids = retrieval_data["train"][batch_ids]
                    query_train_ids = batch_ids

                # 每个 Batch 单独计算编码
                optimizer.zero_grad(set_to_none=True)

                enc = model.encode(smiles_feat=smiles_feat, cell_feat=cell_feat, hypergraph=hypergraph, retrieval_data=retrieval_data)
                logits = model.predict_logits(enc=enc, query_edges=batch_edges, retrieval_data=retrieval_data, group_ids=group_ids, query_train_ids=query_train_ids)
                batch_labels = batch_labels.float().view_as(logits)

                # 当前 Batch 的平均 BCE
                loss = F.binary_cross_entropy_with_logits(logits, batch_labels, reduction="mean")

                loss.backward()
                optimizer.step()

                train_loss_sum += loss.item() * len(batch_ids)

                del enc

            train_loss = train_loss_sum / num_train_samples

            # Validation
            model.eval()
            with torch.no_grad():
                valid_enc = model.encode(smiles_feat=smiles_feat, cell_feat=cell_feat, hypergraph=hypergraph, retrieval_data=retrieval_data)
                valid_metrics, _, valid_loss = evaluate_split(model=model, enc=valid_enc, fold_data=fold_data, split="valid", retrieval_data=retrieval_data, batch_size=eval_batch_size, return_predictions=False)
        
            training_log.append({
                "epoch": epoch,
                "train_loss": train_loss,
                "valid_loss": valid_loss,
                "valid_AUC": valid_metrics["AUC"],
                "valid_AUPR": valid_metrics["AUPR"],
            })
        
            if valid_metrics["AUC"] > best_valid_auc:
                best_valid_auc = valid_metrics["AUC"]
                best_valid_aupr = valid_metrics["AUPR"]
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1    
        
            if epoch == 1 or epoch % 10 == 0:
                print(
                    f"[Fold {fold_idx}] E{epoch:03d} | "
                    f"TrainLoss={train_loss:.4f} | "
                    f"ValidLoss={valid_loss:.4f} | "
                    f"AUC={valid_metrics['AUC']:.4f} | "
                    f"AUPR={valid_metrics['AUPR']:.4f}"
                )
            # ===== Early stopping =====
            if patience_counter >= patience:
                print(
                    f"[Fold {fold_idx}] Early stopping at epoch {epoch} | "
                    f"Best epoch={best_epoch} | "
                    f"Best AUC={best_valid_auc:.4f}| "
                    f"Best AUPR={best_valid_aupr:.4f}"
                )
                break
        
        # Best model
        torch.save(best_state, os.path.join(fold_dir, "best_model.pt"))
        pd.DataFrame(training_log).to_csv(os.path.join(fold_dir, "train_history.csv"),index=False)
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            final_enc = model.encode(smiles_feat=smiles_feat, cell_feat=cell_feat, hypergraph=hypergraph, retrieval_data=retrieval_data)
        
        # Final evaluation
        results = {}
        for split in ("train", "valid", "test"):
            metrics, pred_df, _ = evaluate_split(model=model, enc=final_enc, fold_data=fold_data, split=split, retrieval_data=retrieval_data, batch_size=eval_batch_size, return_predictions=True)
            results[split] = metrics
            pred_df.to_csv(os.path.join(fold_dir, f"{split}_predictions.csv"),index=False)
            print(
                f"[Fold {fold_idx}] {split.capitalize():<11}: "
                f"AUC={metrics['AUC']:.4f} "
                f"AUPR={metrics['AUPR']:.4f}"
            )
        
        summary = {
            "fold": fold_idx,
            "best_epoch": best_epoch,
            "selection_metric": "valid_AUC",
            "best_valid_auc": best_valid_auc,
            "train": results["train"],
            "valid": results["valid"],
            "test": results["test"],
        }
        
        with open(os.path.join(fold_dir, "fold_metrics.json"),"w",encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        row = {"fold": summary["fold"], "best_epoch": summary["best_epoch"], "best_valid_auc": summary["best_valid_auc"]}
        for split in ("train", "valid", "test"):
            for metric in ("AUC", "AUPR"):
                    row[f"{split}_{metric}"] = summary[split][metric]

        rows.append(row)

    summary_df = pd.DataFrame(rows)
    metrics_cols = ["valid_AUC", "valid_AUPR", "test_AUC","test_AUPR"]
    mean_row = {"fold": "Mean", "best_epoch": ""}
    std_row = {"fold": "Std", "best_epoch": ""}

    for col in metrics_cols:
        mean_row[col] = summary_df[col].mean()
        std_row[col] = summary_df[col].std(ddof=1)

    summary_df = pd.concat([summary_df, pd.DataFrame([mean_row, std_row])], ignore_index=True)
    summary_df.to_csv(os.path.join(run_dir, "fold_summary.csv"), index=False)
    print("=" * 120)
    print("[3/3] summary")

    for col in metrics_cols:
        print(f"{col}: {mean_row[col]:.4f} ± {std_row[col]:.4f}")

    print(f"Outputs: {run_dir}")