# HyRes: drug synergy prediction via hypergraph representation learning and relation-aware retrieval

This repository provides the code, data, and pretrained models of HyRes for drug synergy prediction on ONEIL and ALMANAC.

## Installation

Run the following commands from the repository root.

```bash
conda env create -f environment.yml
conda activate HyRes
```

## Training and Prediction

First, train the hypergraph and retrieval branches.

```bash
python main.py --dataset ONEIL --split random --mode hypergraph_only
python main.py --dataset ONEIL --split random --mode retrieval_only
```

Then run the full model.

```bash
python predict.py --dataset ONEIL --split random --mode learn
```
To use the provided pretrained checkpoints, skip the training commands and directly run the prediction command.

Each command runs all five folds. Choose `ONEIL` or `ALMANAC` for `--dataset` and `random`, `cell_line`, or `drug_pair` for `--split`.

## Ablation Studies

Reuse the hypergraph checkpoints and train the modified retrieval branch. Skip the first command if using pretrained checkpoints.

```bash
python main.py --dataset ONEIL --split random --mode retrieval_only --ablation no_dd
python predict.py --dataset ONEIL --split random --mode learn --ablation no_dd
```

Use the same option in both commands to remove drug–drug retrieval (`no_dd`), drug–cell line retrieval (`no_dc`),  synergy score information (`no_score`), or both drug–drug and drug–cell line retrieval (`no_dd_dc`).

## Additional Experiments

```bash
# Evaluate fixed weights
python predict.py --dataset ONEIL --split random --mode fixed

# Predict unmeasured combinations using the trained ALMANAC random-split model
python predict.py --dataset ALMANAC --split random --mode novel
```

## Data and Results

`Data/` contains the datasets and `ExternalSplits/` contains the predefined splits. Checkpoints and results are stored in `result/seed_0/<dataset>/<split>/`. Rerunning an experiment can overwrite its files.
The preprocessed ONEIL and ALMANAC datasets are also available in the [CoSynLLM repository](https://github.com/hairball-su/CoSynLLM/tree/main/Data).

