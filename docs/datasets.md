# Bundled networks

Each model includes gene sequences, metabolite structures, undirected edges and gene status labels. A label of 1 means retention and 0 means deletion. Gene IDs determine column order. The checkpoint records the gene and node IDs, training and validation targets, and a fingerprint of the graph and sequences.

## Model settings

All three checkpoints use the [product variant](custom-data.md#prediction-model) with a training-only logit offset, rotating two-stage sampling and seed 1001. Training uses 24 epochs. The core network uses the last epoch. The two larger networks use the epoch with the highest mean per-target validation AUC. Each threshold maximizes mean validation Macro F1.

| Network | Training targets | Validation | Held out | Selected epoch | Threshold |
| --- | ---: | ---: | ---: | ---: | ---: |
| e_coli_core | 27 | 7 | 7 | 24 | 0.43 |
| iMM904 | 71 | 17 | 17 | 24 | 0.46 |
| iML1515 | 295 | 74 | 74 | 23 | 0.56 |

Targets with identical structure strings or identical full gene status vectors stay in the same partition. The graph includes all nodes. Only training targets supply gene labels for optimization. Validation excludes genes with more than 95% of training labels in one state. Prediction returns every gene.

## Graph and input coverage

Two metabolites share an edge when they occur in the same reaction. The core node set follows the source hub and currency filtering with target and pyruvate restoration. The larger networks use the node sets in the original feature tables. Graph convolution uses both directions of each edge, self-loops and symmetric degree normalization.

| Network | Nodes | Edges | Placeholder proteins | Missing structures, all nodes | Missing structures, labeled targets |
| --- | ---: | ---: | ---: | ---: | ---: |
| e_coli_core | 54 | 177 | 1 | 0 | 0 |
| iMM904 | 1,219 | 6,859 | 16 | 223 | 0 |
| iML1515 | 1,873 | 11,715 | 3 | 207 | 27 |

The core network has 41 labeled targets. Each node structure was checked against its model InChIKey and charge. The s0001 protein remains a placeholder. Both `load_core()` and `load_dataset("e_coli_core")` load this network.

For the larger networks, chemical records were matched by identifier and checked against available annotations. Of 105 iMM904 targets, 97 match the full InChIKey, six match connectivity and two match heavy-element counts only. For iML1515, the corresponding counts are 323, 39 and 54. The [source records](../NOTICE.md) provide the identifiers for checking stereochemistry and charge.

The literal placeholders `MINP` and `c` appear in the output as `sequence_flag=MINP` and `smiles_flag=single_c`. All 27 iML1515 targets with missing structures are in the training partition. Use the flag columns to locate these entries in `predictions.csv`.
