# Custom data

Use [the toy directory](../examples/toy) as a template. Save the tables as UTF-8 CSV with the following headers.

| File | Header | Contents |
| --- | --- | --- |
| genes.csv | `gene,sequence` | Unique gene ID and uppercase amino acid sequence |
| metabolites.csv | `metabolite,smiles` | One unique ID and case-sensitive SMILES per graph node |
| edges.csv | `source,target` | Two different metabolite IDs per undirected edge |
| labels.csv | `metabolite,gene,retained` | One row per gene for each labeled target, with 0 for deletion or 1 for retention |

Include all metabolites you want to score in the graph before training. For an unlabeled target, omit all its label rows. The toy example labels m1 and m2 and predicts m3. The validator checks CSV headers, ID references and label coverage.

To derive edges from a metabolic model, connect pairs of metabolites that share a reaction, filter the hub and currency metabolites for your network and restore the production targets with their incident edges. Reverse and repeated edges are merged by the loader.

## Training and reuse

The SMILES encoder supplies node features during training. The objective sums protein and SMILES reconstruction losses, graph link loss and gene retention loss. The two LSTMs use right padding and mean pooling over valid tokens. Each decoder reconstructs the sequence from its pooled representation. Training uses Adam at 0.001 with eight gene–target pairs per batch, 100 epochs and seed 1001 by default. Use `--seed` and `--epochs` to change the run.

Keep the gene and metabolite tables in their original order when reusing a checkpoint. The checkpoint records a fingerprint of both tables and the normalized edge set. You can remove labels.csv for prediction. Use a new output directory for each command.

## Prediction model

| Option | Prediction and training |
| --- | --- |
| `--variant paper` | Concatenate the three representations, apply a linear layer and train with binary cross-entropy (default). |
| `--variant product` | Multiply the gene vector separately by the SMILES and graph vectors, concatenate the products and apply a linear layer. Correct the training logits for sampling. |

The product variant extends the published model. For each gene with both states, let q1 and q0 be the inclusion probabilities of retained and deleted pairs. Each probability is the product of its gene-level and global sampling fractions. Training adds log(q1/q0) to the raw retention logit before computing binary cross-entropy. Single-state genes use zero offset. At prediction time, GraphGDel applies the sigmoid to the unadjusted logit and compares the resulting score with the saved threshold. Use `rotate` or `fixed` sampling for this variant.

## Sampling

For each gene with both states, draw equal counts of retained and deleted examples. Keep all pairs for genes with a single observed state. Downsample the larger class across the entire training set until the counts match.

| Option | Behavior |
| --- | --- |
| `--sampling rotate` | Draw a new balanced subset every epoch (default). |
| `--sampling fixed` | Shuffle the same balanced subset every epoch. |
| `--sampling protect` | Resample each epoch and retain at least one example of each observed state for every gene that has both states. |

## Validation

Repeat `--validation-target ID` for each labeled target you want to reserve. The validation targets remain in the graph. Their gene labels are excluded from training and sampling. Select targets with distinct structures and strategies to reduce overlap with the training set.

The default `--selection bce` chooses the lowest validation binary cross-entropy. Use `--selection auc` for the highest mean per-target ROC AUC. AUC omits targets with only one state on the scoring panel and requires at least one target with both states. A single threshold from 0.01 to 0.99 maximizes validation Macro F1 averaged over targets, with ties resolved toward 0.5. Validation and threshold selection exclude genes where one state accounts for more than 95% of training targets. With no validation targets, the tool saves the last epoch and uses 0.5.

Use `train(data, path, validation=["target_id"], sampling="rotate", variant="product", selection="auc")` with a labeled validation target and at least two training targets with different gene states. In the bundled toy example m3 has no labels and is reserved for prediction.

## Train on the E. coli core network

This example reserves three labeled targets for validation.

```bash
graphgdel train --core --variant product --epochs 24 --selection auc --validation-target cit_c --validation-target glx_c --validation-target oaa_c --output runs/core
graphgdel predict --core --checkpoint runs/core/model.pt --target succ_e --output runs/core-prediction
```

For an independent evaluation, use the CSV format above and leave the test targets in the graph while keeping their labels in a separate file.
