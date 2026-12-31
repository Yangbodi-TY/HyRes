import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from Data_Process import process_data, safe_text, DATASET_CELL_NAME_COLUMN
from model import DrugSynergyModel
from utils import build_fold_hypergraph, prepare_retrieval_data, seed_everything
from main import evaluate_split, compute_metrics, parse_options

MODE = "learn"
ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "result"
SEED = 0
DATASET, SPLIT = "ALMANAC", "random"
ABLATION, SUBDIR = "full", Path()
FIXED_ALPHAS = [i / 8 for i in range(9)]
SPLITS = ("train", "valid", "test")


def load_novel(model_root):
    columns = ["DrugA", "DrugB", "Cell line"]
    novel = pd.read_csv(
        ROOT / "Data" / "unmeasured drug combinations.csv",
        usecols=columns, encoding="utf-8-sig",
    )[columns]
    drug_df = pd.read_csv(ROOT / "Data" / DATASET / "drug_smiles.csv")
    cell_df = pd.read_csv(ROOT / "Data" / DATASET / "cell line_gene_expression.csv")

    drug_map = {safe_text(name): i for i, name in enumerate(drug_df["name"])}
    cell_name_col = DATASET_CELL_NAME_COLUMN[DATASET]
    cell_map = {safe_text(name): i + len(drug_df) for i, name in enumerate(cell_df[cell_name_col])}

    novel_edges = np.array([
        (*sorted((drug_map[safe_text(a)], drug_map[safe_text(b)])),
         cell_map[safe_text(c)])
        for a, b, c in novel.itertuples(index=False, name=None)
    ], dtype=np.int64)

    table = pd.read_csv(model_root / "learned_weight" / "fold_summary.csv")
    table = table[~table["fold"].isin(["Mean", "Std"])].astype({"fold": int})
    weights = table.set_index("fold", verify_integrity=True)["hypergraph_weight"]
    return novel, novel_edges, weights


@torch.no_grad()
def predict_fold(fold_data, fold_idx, model_root, smiles_feat, cell_feat, novel_edges=None, alpha=None):
    device = smiles_feat.device
    num_nodes = len(smiles_feat) + len(cell_feat)
    hypergraph = build_fold_hypergraph(fold_data, num_nodes, device)
    retrieval_raw= prepare_retrieval_data(fold_data, novel_edges=novel_edges)
    retrieval_data = {
        k: torch.as_tensor(v, device=device,
            dtype=torch.float32 if k in ("record_score", "score_mean", "score_std") else torch.long)
        for k, v in retrieval_raw.items() if v is not None
    }

    def load_model(mode, folder):
        model = DrugSynergyModel(
            smiles_feat.size(1), cell_feat.size(1), 128, 2, 0.1, mode=mode, ablation=ABLATION
        ).to(device)
        path = model_root / folder / f"fold_{fold_idx}" / "best_model.pt"
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        return model.eval().requires_grad_(False)

    hypergraph_model = load_model("hypergraph_only", "hypergraph_only")
    retrieval_model = load_model("retrieval_only", SUBDIR / "retrieval_only")
    hypergraph_enc = hypergraph_model.encode(smiles_feat, cell_feat, hypergraph=hypergraph)
    retrieval_enc = retrieval_model.encode(smiles_feat, cell_feat, retrieval_data=retrieval_data)

    if novel_edges is not None:
        fold_probs = []
        for start in range(0, len(novel_edges), 1024):
            batch = slice(start, start + 1024)
            edges = torch.as_tensor(novel_edges[batch], dtype=torch.long, device=device)
            hypergraph_prob = hypergraph_model.predict_logits(enc=hypergraph_enc, query_edges=edges).sigmoid()
            retrieval_prob = retrieval_model.predict_logits(
                enc= retrieval_enc, query_edges=edges, retrieval_data=retrieval_data, group_ids=retrieval_data["novel"][batch]
            ).sigmoid()
            fold_probs.append((alpha * hypergraph_prob + (1 - alpha) * retrieval_prob).cpu().numpy())
        return np.concatenate(fold_probs)

    for split in SPLITS:
        for name, dtype in (("edges", torch.long), ("labels", torch.float32)):
            key = f"{split}_{name}"
            setattr(fold_data, key, torch.as_tensor(getattr(fold_data, key), dtype=dtype, device=device))

    cache = {}
    for split in SPLITS:
        _, hypergraph_df, _ = evaluate_split(hypergraph_model, hypergraph_enc, fold_data, split)
        _, retrieval_df, _ = evaluate_split(retrieval_model, retrieval_enc, fold_data, split, retrieval_data=retrieval_data)
        y = getattr(fold_data, f"{split}_labels")
        hypergraph_prob = torch.as_tensor(hypergraph_df["prob"].to_numpy(), dtype=torch.float32, device=device)
        retrieval_prob = torch.as_tensor(retrieval_df["prob"].to_numpy(), dtype=torch.float32, device=device)
        cache[split] = (y, hypergraph_prob, retrieval_prob)
    return cache


def learn_alpha(cache, steps=400, lr=0.06):
    train_labels, train_hypergraph_prob, train_retrieval_prob = cache["train"]
    valid_labels, valid_hypergraph_prob, valid_retrieval_prob = cache["valid"]
    theta = torch.nn.Parameter(torch.logit(torch.tensor(0.02, device=train_labels.device)))
    optimizer = torch.optim.Adam([theta], lr=lr)
    best_auc, best_theta, best_step = -float("inf"), None, 0

    for step in range(steps + 1):
        with torch.no_grad():
            alpha = theta.sigmoid()
            valid_prob = alpha * valid_hypergraph_prob + (1 - alpha) * valid_retrieval_prob
            valid_auc = roc_auc_score(valid_labels.cpu().numpy(), valid_prob.cpu().numpy())
            if valid_auc > best_auc:
                best_auc, best_step = valid_auc, step
                best_theta = theta.detach().clone()

        if step == steps:
            break
        optimizer.zero_grad()
        alpha = theta.sigmoid()
        train_prob = (alpha * train_hypergraph_prob + (1 - alpha) * train_retrieval_prob).clamp(1e-7, 1 - 1e-7)
        loss = F.binary_cross_entropy(train_prob, train_labels)
        loss.backward()
        optimizer.step()
    return best_theta.sigmoid().item(), best_step


def save_fold(run_dir, fold_idx, fold_data, cache, alpha, best_step=None):
    fixed = best_step is None
    if fixed:
        run_dir = run_dir / f"alpha_{alpha:.3f}"
    fold_dir = run_dir / f"fold_{fold_idx}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    result = {"fold": fold_idx}
    result.update({"alpha": alpha} if fixed else {"best_step": best_step})
    result.update(hypergraph_weight=alpha, 	retrieval_weight=1 - alpha)
    for split, (labels, hypergraph_prob, retrieval_prob) in cache.items():
        prob = alpha * hypergraph_prob + (1 - alpha) * retrieval_prob
        y_np = labels.cpu().numpy()
        p_np = prob.cpu().numpy()
        metrics = compute_metrics(y_np, p_np)
        auc = metrics["AUC"]
        aupr = metrics["AUPR"]
        result[f"{split}_AUC"] = auc
        result[f"{split}_AUPR"] = aupr

        edge = getattr(fold_data, f"{split}_edges").cpu().numpy()
        pd.DataFrame({"drug_i": edge[:, 0], "drug_j": edge[:, 1], "cell_id": edge[:, 2],
                      "label": y_np, "hypergraph_prob": hypergraph_prob.cpu().numpy(),
                      "retrieval_prob": retrieval_prob.cpu().numpy(), "prob": p_np}).to_csv(
            fold_dir / f"{split}_predictions.csv", index=False)
        print(f"  alpha={alpha:.4f} {split}: AUC={auc:.4f} AUPR={aupr:.4f}")
    return result


def save_summary(rows, run_dir, mode):
    summary = pd.DataFrame(rows)
    if mode == "fixed":
        summary.to_csv(run_dir / "fold_summary.csv", index=False)
        metrics = [f"{split}_{metric}" for split in SPLITS for metric in ("AUC", "AUPR")]
        grouped = summary.groupby("alpha")[metrics].agg(["mean", "std"])
        grouped.columns = [f"{metric}_{stat}" for metric, stat in grouped.columns]
        grouped.to_csv(run_dir / "fixed_alpha_summary.csv")
        print(grouped)
        return

    mean_row = {"fold": "Mean"}
    std_row = {"fold": "Std"}

    for split in ("valid", "test"):
        for metric in ("AUC", "AUPR"):
            col = f"{split}_{metric}"
            mean_row[col] = summary[col].mean()
            std_row[col] = summary[col].std(ddof=1)

            print(f"{col}: {mean_row[col]:.4f} ± {std_row[col]:.4f}")

    summary = pd.concat(
        [summary, pd.DataFrame([mean_row, std_row])],
        ignore_index=True
    )

    summary.to_csv(run_dir / "fold_summary.csv", index=False)


def main(mode=MODE):

    seed_everything(0)  # 融合随机种子独立于预训练种子
    device = "cuda" if torch.cuda.is_available() else "cpu"
    split_name = "random" if mode == "novel" else SPLIT   # 新样本预测始终使用 random
    model_root = MODEL_DIR / f"seed_{SEED}" / DATASET / split_name
    mode_dirs = {
    "learn": "learned_weight",
    "fixed": "fixed_weight",
    "novel": "novel"
    }
    run_dir = model_root / SUBDIR / mode_dirs[mode]
    run_dir.mkdir(parents=True, exist_ok=True)
    data = process_data(dataset=DATASET, split_name=split_name)
    smiles_feat = torch.as_tensor(data["smiles_feat"], dtype=torch.float32, device=device)
    cell_feat = torch.as_tensor(data["cell_feat"], dtype=torch.float32, device=device)

    rows = []
    if mode == "novel":
        novel, novel_edges, weights = load_novel(model_root)

    for fold_idx in sorted(data["folds"]):
        print(f"\nStart Fold {fold_idx}")
        fold_data = copy.copy(data["folds"][fold_idx])
        args = (fold_data, fold_idx, model_root, smiles_feat, cell_feat)
        if mode == "novel":
            rows.append(predict_fold(*args, novel_edges, float(weights.loc[fold_idx])))
            continue

        cache = predict_fold(*args)
        if mode == "learn":
            alpha, step = learn_alpha(cache)
            rows.append(save_fold(run_dir, fold_idx, fold_data, cache, alpha, step))
        else:
            for alpha in FIXED_ALPHAS:
                rows.append(save_fold(run_dir, fold_idx, fold_data, cache, alpha))

    if mode == "novel":
        probs = np.stack(rows)
        novel["mean_prob"] = probs.mean(axis=0)
        novel["std_prob"] = probs.std(axis=0, ddof=1)
        output = run_dir / "novel_predictions.csv"
        novel.sort_values("mean_prob", ascending=False).to_csv(output, index=False)
        print(f"Outputs: {output}")
    else:
        save_summary(rows, run_dir, mode)
        print(f"Outputs: {run_dir}")


if __name__ == "__main__":

    opts = parse_options(MODE, "fixed", "novel")
    DATASET = opts.dataset
    SPLIT = opts.split
    ABLATION = opts.ablation
    SUBDIR = Path(opts.subdir)
    main(opts.mode)