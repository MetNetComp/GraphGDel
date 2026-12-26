"""Fit with two-stage sampling and optional target-held-out validation."""

import random
from pathlib import Path

import torch
from torch.nn import functional as F

from .network import GraphGDel, NetworkData, balanced


def choose_threshold(logits, labels):
    """Select one validation threshold by mean per-target macro F1."""
    p = logits.double().sigmoid()
    thresholds = torch.arange(1, 100, dtype=torch.float64) / 100
    pred = p.unsqueeze(0) >= thresholds[:, None, None]
    y = labels.bool().unsqueeze(0)
    err = (pred != y).sum(-1)
    tp = (pred & y).sum(-1)
    tn = (~pred & ~y).sum(-1)
    f1 = (
        tp.double() / (2 * tp + err).clamp_min(1)
        + tn.double() / (2 * tn + err).clamp_min(1)
    ).mean(1)
    return float(thresholds[max(range(99), key=lambda i: (float(f1[i]), -abs(i - 49)))])


def sampling_offset(labels):
    """Log odds induced by within-gene and global downsampling."""
    counts = torch.stack([(labels == c).sum(0) for c in (0, 1)]).double()
    minority = counts.min(0).values
    both = minority > 0
    kept = torch.where(both, minority, counts)
    totals = kept.sum(1, keepdim=True)
    if not totals.min():
        raise ValueError("Training labels must contain both states")
    probability = kept / counts.clamp_min(1) * totals.min() / totals
    shift = torch.zeros_like(minority)
    shift[both] = (probability[1, both] / probability[0, both]).log()
    return shift.float()


def validation_auc(logits, labels):
    """Mean target ROC AUC with average ranks for tied scores."""
    scores = []
    for z, y in zip(logits, labels):
        pos = z[y.bool()]
        neg = z[~y.bool()].sort().values
        if pos.numel() and neg.numel():
            left = torch.searchsorted(neg, pos)
            right = torch.searchsorted(neg, pos, right=True)
            scores.append((left + right).double().mean() / (2 * neg.numel()))
    if not scores:
        raise ValueError("AUC needs a validation target with both states")
    return torch.stack(scores).mean().item()


def fit(
    data,
    path,
    signature,
    epochs,
    seed,
    device,
    sampling,
    validation,
    variant,
    selection,
):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    if not data.labels or data.features is not None:
        raise ValueError("Use custom tables with labels or load_core()")
    if epochs < 1:
        raise ValueError("Epochs must be positive")
    if sampling not in ("fixed", "rotate", "protect"):
        raise ValueError("Choose fixed, rotate or protect sampling")
    if selection not in ("bce", "auc"):
        raise ValueError("Choose bce or auc selection")
    if variant == "product" and sampling == "protect":
        raise ValueError("Product offset requires rotate or fixed sampling")
    if isinstance(validation, str):
        validation = [validation]
    hold = set(validation or ())
    if hold - data.labels.keys():
        raise ValueError("Validation targets need labels")
    if hold == data.labels.keys():
        raise ValueError("Leave at least one training target")
    torch.manual_seed(seed)
    rng = random.Random(seed)
    d = NetworkData(data, device)
    tr = [j for j, t in enumerate(d.targets) if t not in hold]
    val = [j for j, t in enumerate(d.targets) if t in hold]
    freq = d.y[tr].mean(0)
    mask = (freq >= 0.05) & (freq <= 0.95)
    if val and not mask.any():
        raise ValueError("No variable training genes for validation")
    model = GraphGDel(d, variant).to(device)
    offset = sampling_offset(d.y[tr]).to(device) if variant == "product" else None
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    best = float("inf")
    history = []
    for ep in range(epochs):
        model.train()
        # Consume the same sampling draws so fixed and rotating runs share batch permutations.
        pool = balanced(d, tr, rng, protect=sampling == "protect")
        if ep == 0:
            initial = pool.copy()
        if sampling == "fixed":
            pool = initial.copy()
        rng.shuffle(pool)
        pairs = torch.tensor(pool)
        total = 0.0
        for batch in pairs.split(8):
            opt.zero_grad(set_to_none=True)
            loss = model.losses(d, *batch.T, offset=offset).sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 5, error_if_nonfinite=True
            )
            opt.step()
            total += loss.item() * len(batch)
        history.append(total / len(pairs))
        if val:
            logits = model.predict(d, d.target_node[val]).cpu()[:, mask]
            truth = d.y[val][:, mask]
            bce = F.binary_cross_entropy_with_logits(logits, truth).item()
            criterion = -validation_auc(logits, truth) if selection == "auc" else bce
            if criterion >= best:
                continue
            best = criterion
            cut = choose_threshold(logits, truth)
        else:
            if ep + 1 != epochs:
                continue
            cut = 0.5
        saved = dict(
            format="graphgdel-2",
            model={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            signature=signature,
            threshold=cut,
            epoch=ep + 1,
            validation=sorted(hold),
            sampling=sampling,
            seed=seed,
            validation_bce=bce if val else None,
            variant=variant,
            selection=selection if val else "last",
            training=[d.targets[j] for j in tr],
            genes=d.genes,
            nodes=d.nodes,
            aa=d.aa,
            chars=d.chars,
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        torch.save(saved, f)
    return history
