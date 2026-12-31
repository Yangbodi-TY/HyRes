from __future__ import annotations
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT / "Data"
EXTERNAL_SPLIT_ROOT = PROJECT_ROOT / "ExternalSplits"
DATASET_CELL_NAME_COLUMN = {"ONEIL": "SAMPLE_NAME","ALMANAC": "Cellline"}

# 数据结构
@dataclass
class FoldData:
    train_edges: np.ndarray; train_labels: np.ndarray; train_scores: np.ndarray
    valid_edges: np.ndarray; valid_labels: np.ndarray
    test_edges: np.ndarray; test_labels: np.ndarray

#安全读取字符
def safe_text(value) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()

#标准化数据
def zscore_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    mean = np.nanmean(x, axis=0, keepdims=True)
    std = np.nanstd(x, axis=0, keepdims=True)
    std[std == 0] = 1.0
    x = np.nan_to_num((x - mean) / std, nan=0.0, posinf=0.0, neginf=0.0)
    return x.astype(np.float32)

#读取文件
def read_table(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8", encoding_errors="replace")

#找外部划分的路径
def discover_external_folds(external_split_dir: str | os.PathLike,) -> Tuple[List[int], Dict[int, Dict[str, Path]], Path]:
    split_dir = Path(external_split_dir)
    fold_ids = list(range(5))
    fold_files = {
        fold_id: {
            "train": split_dir / f"fold_{fold_id}_train.csv",
            "valid": split_dir / f"fold_{fold_id}_valid.csv",
        }
        for fold_id in fold_ids
    }
    return fold_ids, fold_files, split_dir / "independent_test.csv"

#药物特征smiles编码
def calc_smiles_features(smiles_list: List[str], radius: int = 6, n_bits: int = 300) -> np.ndarray:
    generator = GetMorganGenerator(radius=radius, fpSize=n_bits)
    descriptor_funcs = [func for _, func in Descriptors._descList]

    rows = []
    for smiles in smiles_list:
        mol = Chem.MolFromSmiles(safe_text(smiles))
        fp_obj = generator.GetFingerprint(mol)
        fp = np.zeros(n_bits, dtype=np.float32)
        for bit in fp_obj.GetOnBits():
            fp[int(bit)] = 1.0

        desc = np.asarray(
            [float(func(mol)) for func in descriptor_funcs],
            dtype=np.float32,
        )
        rows.append(np.concatenate([fp, desc], axis=0))

    feat = np.vstack(rows).astype(np.float32)
    return zscore_normalize(feat)


#直接读取细胞系特征
def build_cell_features(cell_df, cell_name_col: str,) -> np.ndarray:
    feature_df = cell_df.drop(columns=[cell_name_col])
    features = feature_df.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
    return features

#将原始CID和细胞系名称映射为模型能看懂的ID 并返回超边数组和标签数组
def map_split_df(df: pd.DataFrame, drug_map: Dict[str, int],cell_map: Dict[str, int],) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    edges = []
    labels = []
    scores = []

    for _, row in df.iterrows():
        drug_a = drug_map[safe_text(row["DrugA"])]
        drug_b = drug_map[safe_text(row["DrugB"])]
        cell_id = cell_map[safe_text(row["CellLine"])]

        a, b = sorted([int(drug_a), int(drug_b)])
        edges.append((a, b, int(cell_id)))
        labels.append(int(row["label"]))
        scores.append(float(row["Score"]))

    return np.asarray(edges, dtype=np.int64), np.asarray(labels, dtype=np.int64), np.asarray(scores, dtype=np.float32)

#返回一折的数据
def make_fold_data(train_df: pd.DataFrame,valid_df: pd.DataFrame, test_df: pd.DataFrame, drug_map: Dict[str, int],cell_map: Dict[str, int],) -> FoldData:
    
    train_edges, train_labels, train_scores = map_split_df(train_df, drug_map, cell_map)
    valid_edges, valid_labels, _ = map_split_df(valid_df, drug_map, cell_map)
    test_edges, test_labels, _ = map_split_df(test_df, drug_map, cell_map)

    fold = FoldData(train_edges=train_edges, train_labels=train_labels, train_scores=train_scores, valid_edges=valid_edges, valid_labels=valid_labels, test_edges=test_edges, test_labels=test_labels)
    return fold

def process_data(dataset: str = "ONEIL",split_name: str = "random") -> Dict:

    print("[Process] Dataset:", dataset)
    print("[Process] Split:", split_name)
    dataset_dir = DATA_ROOT / dataset
    split_dir_name = f"{split_name}_seed1234"
    external_split_dir = EXTERNAL_SPLIT_ROOT / dataset / split_dir_name
    drug_df=read_table(dataset_dir / "drug_smiles.csv")
    cell_df = read_table(dataset_dir / "cell line_gene_expression.csv")
    num_drugs=len(drug_df)
    num_cells=len(cell_df)
    smiles_feat = calc_smiles_features(drug_df["isosmiles"].tolist())
    cell_name_col = DATASET_CELL_NAME_COLUMN[dataset]
    cell_features = build_cell_features(cell_df, cell_name_col=cell_name_col )
    #映射
    drug_map = dict(zip(drug_df["pubchemid"].map(safe_text),range(num_drugs)))
    cell_map = dict(zip(cell_df[cell_name_col].map(safe_text),range(num_drugs, num_drugs + num_cells)))

    fold_ids, fold_files, test_file = discover_external_folds(external_split_dir)#id一个整数列表，包含所有找到的折 ID（例如 [0, 1, 2,3, 4]）
    #files一个字典，键为折 ID，值为另一个字典，包含 "train" 和 "valid" 两个键，分别指向对应的 CSV 文件路径。 #独立测试集 independent_test.csv 的路径
    test_df = read_table(test_file)
    folds: Dict[int, FoldData] = {}

    for fold_id in fold_ids:
        files = fold_files[fold_id]
        fold = make_fold_data(train_df=read_table(files["train"]), valid_df=read_table(files["valid"]), test_df=test_df, drug_map= drug_map, cell_map=cell_map)
        folds[fold_id] = fold

    return {
        "folds": folds, "smiles_feat": smiles_feat, "cell_feat": cell_features}