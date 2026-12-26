# GraphGDel

**[Download Python (.whl)](https://github.com/MetNetComp/GraphGDel/releases/download/v0.3.1/graphgdel-0.3.1-py3-none-any.whl)** · [v0.3.1 release notes](https://github.com/MetNetComp/GraphGDel/releases/tag/v0.3.1)

GraphGDel predicts candidate gene deletion strategies for growth-coupled production of a target metabolite. It combines protein sequences, metabolite structures and the reaction network of a genome-scale metabolic model.

[Paper · IEEE TCBB 2026](https://doi.org/10.1109/TCBBIO.2026.3714738) · [Python installation](#python) · [Quick start](#quick-start) · [Your own data](#use-your-own-data) · [Outputs](#read-the-results) · [Python API](#python-api)

## How GraphGDel works

![GraphGDel sequence encoders, metabolite graph and gene status predictor](docs/figures/overview.png)

1. **Encode proteins and metabolites.** Gene-M reads the amino acid sequence of each gene’s protein. Meta-M reads each metabolite’s SMILES string. Both use LSTM autoencoders trained to reconstruct their input sequences.
2. **Locate the target in the network.** The graph connects metabolites that share a reaction. Graph-M starts with the molecular features from Meta-M and uses two graph convolutional layers to gather information from neighbors up to two edges away.
3. **Predict a deletion strategy.** For each gene, Pred-M combines the protein features with the target’s molecular and network features to score gene retention. Genes scoring below the model’s threshold form the candidate deletion set.

GraphGDel learns from gene deletion strategies collected from [MetNetComp](https://www.genome.jp/metnetcomp/database1/indexFiles/). Each strategy supplies gene retention and deletion labels for a target metabolite. The model learns to predict these labels from molecular features and the metabolic network.

The paper’s classifier concatenates the three feature vectors. The bundled models use [element-wise products](docs/custom-data.md#prediction-model) so that the contribution of each protein feature can vary with the target.

## Installation

### Python

Use Python 3.10 or later in a virtual environment. From the directory containing the downloaded wheel, run

```bash
python -m pip install ./graphgdel-0.3.1-py3-none-any.whl
```

To install from source, run `python -m pip install .` in the repository root. GraphGDel uses PyTorch 2.6 or later and runs on CPU by default. With CUDA-enabled PyTorch, add `--device cuda` to a training or prediction command.

## Quick start

List the bundled networks and predict a candidate deletion strategy for succinate using the E. coli core model.

```bash
graphgdel datasets
graphgdel predict --dataset e_coli_core --target succ_e --output runs/succinate
```

Omit `--target` to score all 54 core nodes or all labeled targets in iMM904 and iML1515. Use a new output directory for each run. The wheel includes the networks and models for offline use.

| Network | Genes | Labeled targets | Graph nodes |
| --- | ---: | ---: | ---: |
| e_coli_core | 137 | 41 | 54 |
| iMM904 | 905 | 105 | 1,219 |
| iML1515 | 1,516 | 443 | 1,873 |

The bundled models use the [product variant](docs/custom-data.md#prediction-model). New training runs default to the paper’s linear classifier. See [network inputs and thresholds](docs/datasets.md) for each model.

## Use your own data

From a source checkout, try the [three-gene example](examples/toy/).

```bash
graphgdel validate --data examples/toy
graphgdel train --data examples/toy --epochs 2 --output runs/toy
graphgdel predict --data examples/toy --checkpoint runs/toy/model.pt --target m3 --output runs/toy-results
```

Replace the example files with your own UTF-8 tables. See the [input and training guide](docs/custom-data.md) for validation, sampling and model settings.

| File | CSV header | Required for |
| --- | --- | --- |
| genes.csv | `gene,sequence` | Training and prediction |
| metabolites.csv | `metabolite,smiles` | Training and prediction |
| edges.csv | `source,target` | Training and prediction |
| labels.csv | `metabolite,gene,retained` | Training |

To prepare `labels.csv` from [MetNetComp](https://www.genome.jp/metnetcomp/database1/indexFiles/), select a reference strategy for each target in your model. Write one row per gene–target pair, with `retained` set to `1` for a retained gene or `0` for a deleted gene. Use the same IDs as in `genes.csv` and `metabolites.csv`.

## Read the results

Open `runs/succinate/predictions.csv`. Each row describes one gene for one target metabolite.

| Column | Meaning |
| --- | --- |
| `metabolite`, `gene` | Input identifiers |
| `retention_score` | Predicted retention score from 0 to 1 |
| `retained` | **1** for retention, **0** for candidate deletion |
| `sequence_flag`, `smiles_flag` | Placeholder protein sequence or metabolite structure, if present |

A score at or above the model’s threshold predicts retention. Use `--threshold` to change the cutoff. Evaluate growth and product flux for the candidate deletion set in the metabolic model.

## Python API

```python
from graphgdel import load_dataset, predict

network = load_dataset("e_coli_core")
rows = predict(network, "succ_e")
print([row["gene"] for row in rows if not row["retained"]])
```

## Repository guide

[Python package](src/graphgdel/) · [Examples](examples/) · [Documentation](docs/) · [Tests](tests/)

## License

The software uses the [MIT License](LICENSE). See [data, weights and artwork](NOTICE.md) for attribution and source terms.

## Citation

Ziwei Yang and Takeyuki Tamura. [GraphGDel: Constructing and Learning Graph Representations of Genome-Scale Metabolic Models for Growth-Coupled Gene Deletion Prediction](https://doi.org/10.1109/TCBBIO.2026.3714738). *IEEE Transactions on Computational Biology and Bioinformatics*, 2026.
