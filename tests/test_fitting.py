import random
from pathlib import Path

import pytest
import torch

from graphgdel import load_core, load_directory, predict, train
from graphgdel.fitting import choose_threshold
from graphgdel.network import GraphGDel, NetworkData, balanced

TOY = Path(__file__).parents[1] / "examples" / "toy"


def test_reviewed_core():
    data = load_core()
    d = NetworkData(data, "cpu")
    assert (len(d.genes), len(d.nodes), len(d.targets), len(d.pos)) == (
        137,
        54,
        41,
        354,
    )
    assert [d.nodes[i] for i in d.target_node] == d.targets
    tr = list(range(30))
    pairs = balanced(d, tr, random.Random(12))
    assert len(set(pairs)) == len(pairs)
    assert set(t for t, g in pairs) <= set(tr)
    assert sum(int(d.y[t, g]) for t, g in pairs) * 2 == len(pairs)
    assert torch.allclose(d.adj, d.adj.T)


def test_gradients():
    d = NetworkData(load_directory(TOY), "cpu")
    model = GraphGDel(d)
    t, g = torch.tensor(balanced(d, [0, 1], random.Random(1))).T
    losses = model.losses(d, t, g)
    losses.sum().backward()
    assert losses.shape == (4,)
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
    )


@pytest.mark.parametrize("sampling", ["rotate", "fixed", "protect"])
def test_held_out(tmp_path, sampling):
    d = load_directory(TOY)
    d.labels["m3"] = "010"
    f = tmp_path / "model.pt"
    train(d, f, epochs=2, sampling=sampling, validation=["m3"])
    saved = torch.load(f, weights_only=True)
    assert saved["validation"] == ["m3"]
    assert 0 < saved["threshold"] < 1 and saved["epoch"] in (1, 2)
    d.labels = {}
    result = predict(d, "m3", checkpoint=f)
    assert result == predict(d, "m3", checkpoint=f, threshold=saved["threshold"])


def test_cutoff():
    p = torch.tensor([[0.1, 0.2, 0.4, 0.43]])
    t = choose_threshold(p.logit(), torch.tensor([[0, 0, 1, 1]]))
    assert 0.2 < t <= 0.4


def test_invalid_sampling(tmp_path):
    data = load_directory(TOY)
    with pytest.raises(ValueError, match="labels"):
        train(data, tmp_path / "m", validation=["m3"])
    data.labels = {"m1": "111"}
    with pytest.raises(ValueError, match="both states"):
        train(data, tmp_path / "m", epochs=1)


def test_protect():
    d = NetworkData(load_core(), "cpu")
    tr = list(range(27))
    pairs = balanced(d, tr, random.Random(1001), protect=True)
    assert len(pairs) == len(set(pairs))
    assert sum(int(d.y[t, g]) for t, g in pairs) * 2 == len(pairs)
    for g in range(len(d.genes)):
        if len(d.y[tr, g].unique()) == 2:
            assert {int(d.y[t, j]) for t, j in pairs if j == g} == {0, 1}


def test_product_roundtrip(tmp_path):
    data = load_directory(TOY)
    data.labels["m3"] = "010"
    path = tmp_path / "fit.pt"
    train(data, path, epochs=2, variant="product", selection="auc", validation=["m3"])
    saved = torch.load(path, weights_only=True)
    assert saved["variant"] == "product"
    assert saved["training"] == ["m1", "m2"]
    assert saved["selection"] == "auc"
    data.labels.clear()
    rows = predict(data, "m3", checkpoint=path)
    assert len(rows) == 3
    with pytest.raises(ValueError, match="requires rotate"):
        train(
            load_directory(TOY), tmp_path / "bad", variant="product", sampling="protect"
        )


def test_offset_and_auc():
    from graphgdel.fitting import sampling_offset, validation_auc

    labels = torch.tensor([[1, 1], [1, 1], [1, 1], [0, 1]])
    offset = sampling_offset(labels)
    # The variable gene contributes one positive among five after stage one.
    torch.testing.assert_close(offset, torch.tensor([1 / 15, 1.0]).log())
    assert (
        validation_auc(torch.tensor([[0.0, 1.0, 1.0]]), torch.tensor([[0, 1, 0]]))
        == 0.75
    )
    with pytest.raises(ValueError, match="both states"):
        validation_auc(torch.ones(1, 2), torch.ones(1, 2))


def test_core_identity_and_threshold():
    from graphgdel import load_dataset
    from graphgdel.dataio import ROOT

    data = load_dataset("e_coli_core")
    saved = torch.load(
        ROOT / "e_coli_core" / "model.pt", map_location="cpu", weights_only=True
    )
    assert saved["genes"] == list(data.genes)
    assert saved["nodes"] == list(data.smiles)
    assert set(saved["training"]).isdisjoint(saved["validation"])
    rows = predict(data, "succ_e")
    assert all(
        row["retained"] == int(row["retention_score"] >= saved["threshold"])
        for row in rows
    )
    data.genes["s0001"] = "MA"
    with pytest.raises(ValueError, match="differ"):
        predict(data, "succ_e")


@pytest.mark.parametrize(
    "name,epoch,cut,train_size,val_size,n_missing",
    [("iMM904", 24, 0.46, 71, 17, 0), ("iML1515", 23, 0.56, 295, 74, 27)],
)
def test_large_network_checkpoint(name, epoch, cut, train_size, val_size, n_missing):
    from graphgdel import load_dataset
    from graphgdel.api import _signature
    from graphgdel.dataio import ROOT

    data = load_dataset(name)
    state = torch.load(ROOT / name / "model.pt", weights_only=True, map_location="cpu")
    assert state["variant"] == "product"
    assert state["signature"] == _signature(data)
    assert state["epoch"] == epoch and state["threshold"] == cut
    assert state["genes"] == list(data.genes)
    assert state["nodes"] == list(data.smiles)
    training, validation = set(state["training"]), set(state["validation"])
    assert (len(training), len(validation)) == (train_size, val_size)
    assert (
        training.isdisjoint(validation) and training | validation <= data.labels.keys()
    )
    missing = {k for k in data.labels if data.smiles[k] == "c"}
    assert len(missing) == n_missing and missing <= training
    target = next(k for k in data.labels if k not in training | validation)
    rows = predict(data, target)
    assert all(r["retained"] == int(r["retention_score"] >= cut) for r in rows)
