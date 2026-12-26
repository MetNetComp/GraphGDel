"""Prediction and training on one metabolic network."""

import hashlib
import json
from contextlib import nullcontext

import torch

from .dataio import DATASETS, ROOT
from .fitting import fit
from .model import Model, adjacency, tokenize
from .network import GraphGDel, NetworkData


def _signature(data):
    inputs = [list(data.genes.items()), list(data.smiles.items()), data.edges]
    return hashlib.sha256(json.dumps(inputs).encode()).hexdigest()


def _prepare(data, device, link):
    legacy = data.features is not None
    genes, ng = tokenize(data.genes.values(), legacy, device)
    sm, nm = tokenize(data.smiles.values(), legacy, device)
    index = {k: i for i, k in enumerate(data.nodes)}
    adj = adjacency(data.edges, index, device)
    idx = torch.tensor([index[k] for k in data.smiles], device=device)
    return Model(ng, nm, len(index), link).to(device), genes, sm, adj, idx


@torch.inference_mode()
def predict(data, target=None, *, checkpoint=None, threshold=None, device="cpu"):
    """Return one record per target and gene in input order."""
    if threshold is not None and not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1")
    if target is not None and target not in data.smiles:
        raise ValueError(f"Unknown target {target}")
    saved = {}
    legacy = data.features is not None
    if not legacy and checkpoint is None and data.name in DATASETS:
        checkpoint = ROOT / data.name / "model.pt"
    if legacy:
        if checkpoint is not None:
            raise ValueError("Use the checkpoint bundled with this network")
        state = torch.load(
            ROOT / data.name / "model.pt", map_location="cpu", weights_only=True
        )
    else:
        if checkpoint is None:
            raise ValueError("Provide a trained checkpoint for custom inputs")
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved.get("signature") != _signature(data):
            raise ValueError(
                "Input IDs, sequences, ordering or edges differ from training"
            )
        state = saved["model"]
    if threshold is None:
        threshold = saved.get("threshold", 0.5)
    if saved.get("format") == "graphgdel-2":
        d = NetworkData(data, device)
        net = GraphGDel(d, saved.get("variant", "paper")).to(device)
        net.load_state_dict(state, strict=True)
        names = d.nodes
        if target is not None:
            names = [target]
        elif data.name in ("iMM904", "iML1515") and d.targets:
            names = d.targets
        node_index = {k: i for i, k in enumerate(d.nodes)}
        precision = nullcontext()
        if torch.device(device).type == "cuda":
            precision = torch.backends.cudnn.flags(enabled=True, allow_tf32=False)
        with precision:
            probs = net.predict(d, [node_index[k] for k in names]).sigmoid()
    else:
        model, g, s, adj, idx = _prepare(
            data, device, "gcn_model.link_pred.weight" in state
        )
        model.load_state_dict(state, strict=True)
        model.eval()
        m = model.smiles_model(s, legacy)[0]
        x = torch.tensor(list(data.features.values()), device=device) if legacy else m
        z = model.gcn_model(x, adj)[idx]
        names = list(data.smiles)
        if target is not None:
            i = names.index(target)
            names = [target]
            m, z = m[i : i + 1], z[i : i + 1]
        h = torch.cat([model.gene_lstm(batch, legacy)[0] for batch in g.split(32)])
        probs = model.scores(h, m, z).sigmoid()
    if not torch.isfinite(probs).all():
        raise ValueError("Non-finite model output")
    return [
        {
            "metabolite": k,
            "gene": gene,
            "retention_score": p,
            "retained": int(p >= threshold),
            "sequence_flag": "MINP" if data.genes[gene] == "MINP" else "",
            "smiles_flag": "single_c" if data.smiles[k] == "c" else "",
        }
        for k, row in zip(names, probs.tolist())
        for gene, p in zip(data.genes, row)
    ]


def train(
    data,
    checkpoint,
    *,
    epochs=100,
    seed=1001,
    device="cpu",
    sampling="rotate",
    validation=None,
    variant="paper",
    selection="bce",
):
    """Fit a graph model. Supply validation target IDs for epoch and threshold selection."""
    return fit(
        data,
        checkpoint,
        _signature(data),
        epochs,
        seed,
        device,
        sampling,
        validation,
        variant,
        selection,
    )
