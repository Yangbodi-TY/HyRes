from pathlib import Path
import numpy as np
import pandas as pd

# 只需要调整这两个输入路径和一个输出目录
DATASETS = {
    "ONEIL": r"Data/ONEIL/drug_synergy.csv",
    "ALMANAC": r"Data/ALMANAC/drug_synergy.csv",
}
OUT = Path("ExternalSplits")
SEED, K, TEST_RATIO, THRESHOLD = 1234, 5, 0.1, 30.0
MODES = {"random": None, "drug_pair": "DrugPair", "cell_line": "CellLine"}
COLS = ["DrugA", "DrugB", "CellLine", "Score", "label"]


def load_data(path):
    df = pd.read_csv(path).rename(columns={
        "drug_a": "DrugA", "drug_b": "DrugB", "cell_line": "CellLine", "synergy": "Score"
    })[["DrugA", "DrugB", "CellLine", "Score"]].copy()
    for c in ("DrugA", "DrugB", "CellLine"):
        df[c] = df[c].map(lambda x: "" if pd.isna(x) else str(x).strip())
    df["Score"] = pd.to_numeric(df["Score"], errors="coerce")
    df["DrugPair"] = ["||".join(sorted((a, b))) for a, b in zip(df.DrugA, df.DrugB)]
    df = df.groupby(["DrugPair", "CellLine"], as_index=False).agg(
        DrugA=("DrugA", "first"), DrugB=("DrugB", "first"), Score=("Score", "mean")
    )
    df["label"] = (df.Score >= THRESHOLD).astype(int)
    df["sample_id"] = [f"S{i:08d}" for i in range(len(df))]
    return df


def split_test(df):
    rng, selected = np.random.default_rng(SEED), []
    for _, group in df.groupby("label"):
        ids = group.sample_id.to_numpy().copy()
        rng.shuffle(ids)
        selected.extend(ids[:max(1, round(len(ids) * TEST_RATIO))])
    mask = df.sample_id.isin(selected)
    return df[~mask].reset_index(drop=True), df[mask].reset_index(drop=True)


def make_folds(pool, entity):
    rng = np.random.default_rng(SEED + 1000)
    if entity is None:
        chunks = [[] for _ in range(K)]
        for _, group in pool.groupby("label"):
            ids = group.sample_id.to_numpy().copy()
            rng.shuffle(ids)
            for i, part in enumerate(np.array_split(ids, K)):
                chunks[i].extend(part.tolist())
        return [pool[pool.sample_id.isin(ids)].reset_index(drop=True) for ids in chunks]
    ids = pool[entity].drop_duplicates().to_numpy().copy()
    rng.shuffle(ids)
    return [pool[pool[entity].isin(part)].reset_index(drop=True)
            for part in np.array_split(ids, K)]


def main():
    for dataset, path in DATASETS.items():
        pool, test = split_test(load_data(path))
        for mode, entity in MODES.items():
            out = OUT / dataset / f"{mode}_seed{SEED}"
            out.mkdir(parents=True, exist_ok=True)
            test[COLS].to_csv(out / "independent_test.csv", index=False)
            folds = make_folds(pool, entity)
            assert sum(map(len, folds)) == len(pool)
            assert len(set().union(*(set(f.sample_id) for f in folds))) == len(pool)
            for i, valid in enumerate(folds):
                train = pd.concat(folds[:i] + folds[i + 1:], ignore_index=True)
                assert set(train.sample_id).isdisjoint(valid.sample_id)
                if entity:
                    assert set(train[entity]).isdisjoint(valid[entity])
                train = train.sample(frac=1, random_state=SEED + i)
                valid = valid.sample(frac=1, random_state=SEED + i + 100)
                train[COLS].to_csv(out / f"fold_{i}_train.csv", index=False)
                valid[COLS].to_csv(out / f"fold_{i}_valid.csv", index=False)
            print(f"[Done] {dataset}/{mode}")


if __name__ == "__main__":
    main()
