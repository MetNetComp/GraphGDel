"""Input tables and ID checks for GraphGDel."""

import csv
import gzip
import json
import math
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).parent / "data"
DATASETS = ("e_coli_core", "iMM904", "iML1515")


@dataclass
class Dataset:
    genes: dict[str, str]
    smiles: dict[str, str]
    edges: list
    labels: dict[str, str]
    features: dict | None = None
    name: str | None = None

    def __post_init__(self):
        if not self.genes or not self.smiles or not self.edges:
            raise ValueError("Supply genes, metabolites and at least one edge")
        for gene, seq in self.genes.items():
            if not gene or not seq or set(seq) - set("ABCDEFGHIJKLMNOPQRSTUVWXYZ"):
                raise ValueError(f"Invalid protein sequence for {gene}")
        for k, v in self.smiles.items():
            if not k or not v or any(c.isspace() for c in v):
                raise ValueError(f"Missing or invalid SMILES for {k}")
        if self.features is not None and (
            self.smiles.keys() - self.features.keys()
            or any(
                len(row) != 64 or not all(map(math.isfinite, row))
                for row in self.features.values()
            )
        ):
            raise ValueError("Check node coverage and features")
        for a, b in self.edges:
            if a == b or a not in self.nodes or b not in self.nodes:
                raise ValueError(f"Invalid edge {a}, {b}")
        for k, row in self.labels.items():
            if (
                k not in self.smiles
                or len(row) != len(self.genes)
                or set(row) - set("01")
            ):
                raise ValueError(f"Invalid label row for {k}")

    @property
    def nodes(self):
        return self.features if self.features is not None else self.smiles


def load_dataset(name):
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset {name}")
    if name == "e_coli_core":
        return load_core()
    with gzip.open(ROOT / name / "inputs.json.gz", "rt", encoding="utf8") as f:
        return Dataset(**json.load(f), name=name)


def _rows(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.reader(f)
        if next(rows, None) != fields.split(","):
            raise ValueError(f"{path.name} needs header {fields}")
        for i, row in enumerate(rows, 2):
            row = [v.strip() for v in row]
            if len(row) != len(fields.split(",")) or not all(row):
                raise ValueError(f"Check {path.name} line {i}")
            yield row


def _unique(rows):
    data = {}
    for k, v in rows:
        if k in data:
            raise ValueError(f"Duplicate ID {k}")
        data[k] = v
    return data


def load_directory(path):
    path = Path(path)
    genes = _unique(_rows(path / "genes.csv", "gene,sequence"))
    smiles = _unique(_rows(path / "metabolites.csv", "metabolite,smiles"))
    edges = sorted(
        {tuple(sorted(pair)) for pair in _rows(path / "edges.csv", "source,target")}
    )
    labels = {}
    if (path / "labels.csv").exists():
        pairs = {}
        for m, g, y in _rows(path / "labels.csv", "metabolite,gene,retained"):
            if (
                m not in smiles
                or g not in genes
                or y not in ("0", "1")
                or g in pairs.setdefault(m, {})
            ):
                raise ValueError(f"Invalid or duplicate label for {m}, {g}")
            pairs[m][g] = y
        for m, row in pairs.items():
            if row.keys() != genes.keys():
                raise ValueError(f"Missing gene labels for {m}")
            labels[m] = "".join(row[g] for g in genes)
    return Dataset(genes, smiles, edges, labels)


def load_core():
    """Load the reviewed core network with structures for every graph node."""
    with (ROOT / "e_coli_core" / "reviewed.json").open(encoding="utf8") as f:
        d = json.load(f)
    return Dataset(
        d["genes"],
        d["smiles"],
        d["edges"],
        {k: "".join(map(str, row)) for k, row in d["labels"].items()},
        name="e_coli_core",
    )
