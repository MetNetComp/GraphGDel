import csv
import shutil
from pathlib import Path

import pytest
import torch

from graphgdel import load_dataset, load_directory, predict, train
from graphgdel.cli import main
from graphgdel.model import Model, adjacency

TOY = Path(__file__).parents[1] / "examples" / "toy"


@pytest.mark.parametrize(
    "name,n,t,v,e",
    [
        ("e_coli_core", 137, 41, 54, 177),
        ("iMM904", 905, 105, 1219, 6859),
        ("iML1515", 1516, 443, 1873, 11715),
    ],
)
def test_bundles(name, n, t, v, e):
    d = load_dataset(name)
    assert (len(d.genes), len(d.labels), len(d.nodes), len(d.edges)) == (n, t, v, e)
    assert len(d.smiles) == (v if d.features is None else t)
    assert d.labels.keys() <= d.smiles.keys()
    r = predict(d, next(iter(d.labels)), threshold=0.5)
    assert [x["gene"] for x in r] == list(d.genes)
    assert all(
        0 <= x["retention_score"] <= 1
        and x["retained"] == int(x["retention_score"] >= 0.5)
        for x in r
    )


def test_batch():
    d = load_dataset("e_coli_core")
    r = predict(d, "succ_e")
    batch = [x for x in predict(d) if x["metabolite"] == "succ_e"]
    assert [x["retention_score"] for x in batch] == pytest.approx(
        [x["retention_score"] for x in r], abs=1e-6
    )
    assert d.labels["succ_e"][list(d.genes).index("b0008")] == "1"


def test_graph():
    a = adjacency([("a", "b")], {"a": 0, "b": 1, "c": 2}, "cpu").to_dense()
    torch.testing.assert_close(
        a, torch.tensor([[0.5, 0.5, 0], [0.5, 0.5, 0], [0, 0, 1.0]])
    )


def test_head():
    model = Model(4, 4, 3, True)
    g, m, z = torch.randn(2, 64), torch.randn(3, 64), torch.randn(3, 64)
    expected = torch.stack(
        [
            model.fc(torch.cat([gene, meta, node]))
            for meta, node in zip(m, z)
            for gene in g
        ]
    )
    torch.testing.assert_close(model.scores(g, m, z), expected.reshape(3, 2))


def test_roundtrip(tmp_path):
    d = load_directory(TOY)
    assert d.labels == {"m1": "011", "m2": "101"}
    path = tmp_path / "model.pt"
    assert len(train(d, path, epochs=1)) == 1
    d.labels.clear()
    r = predict(d, "m3", checkpoint=path, threshold=0)
    assert len(r) == 3 and all(row["retained"] == 1 for row in r)
    d.smiles["m3"] = "CC"
    with pytest.raises(ValueError, match="differ"):
        predict(d, checkpoint=path)


@pytest.mark.parametrize(
    "file,line",
    [
        ("genes", "g1,MA"),
        ("edges", "m1,missing"),
        ("labels", "m3,g1,0"),
        ("labels", "m1,g1,1"),
        ("labels", "m3,g1,2"),
    ],
)
def test_invalid(tmp_path, file, line):
    shutil.copytree(TOY, tmp_path / "data")
    with (tmp_path / "data" / (file + ".csv")).open("a") as f:
        print(line, file=f)
    with pytest.raises(ValueError):
        load_directory(tmp_path / "data")


def test_cli(tmp_path):
    args = [
        "predict",
        "--dataset",
        "e_coli_core",
        "--target",
        "succ_e",
        "--output",
        str(tmp_path / "out"),
    ]
    main(args)
    with (tmp_path / "out" / "predictions.csv").open() as f:
        assert len(list(csv.DictReader(f))) == 137
    with pytest.raises(SystemExit):
        main(args)


def test_invalid_target():
    with pytest.raises(ValueError, match="Unknown target"):
        predict(load_dataset("e_coli_core"), "missing")


def test_cli_product(tmp_path):
    fit = tmp_path / "train"
    main(
        [
            "train",
            "--data",
            str(TOY),
            "--output",
            str(fit),
            "--epochs",
            "1",
            "--variant",
            "product",
        ]
    )
    out = tmp_path / "pred"
    main(
        [
            "predict",
            "--data",
            str(TOY),
            "--checkpoint",
            str(fit / "model.pt"),
            "--target",
            "m3",
            "--output",
            str(out),
        ]
    )
    with (out / "predictions.csv").open() as f:
        assert len(list(csv.DictReader(f))) == 3
