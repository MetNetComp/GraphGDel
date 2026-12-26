"""Sequence autoencoders and a two-layer graph encoder."""

from collections import Counter

import torch
from torch import nn
from torch.nn import functional as F


def tokenize(values, legacy, device):
    strings = [v.lower() if legacy else v for v in values]
    counts = Counter("".join(strings))
    chars = [c for c, _ in counts.most_common()] if legacy else sorted(counts)
    index = {c: i for i, c in enumerate(chars, 1)}
    width = max(map(len, strings))
    rows = []
    for s in strings:
        ids = [index[c] for c in s]
        pad = [0] * (width - len(s))
        rows.append(pad + ids if legacy else ids + pad)
    return torch.tensor(rows, device=device), len(chars) + 1


class Sequence(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.embedding = nn.Embedding(size, 32)
        self.lstm = nn.LSTM(32, 64, batch_first=True)
        self.layer_norm = nn.LayerNorm(64)
        self.fc = nn.Linear(64, 64)
        self.decoder_lstm = nn.LSTM(64, 64, batch_first=True)
        self.decoder_fc = nn.Linear(64, size)

    def forward(self, x, legacy):
        if not legacy:
            x = x[:, : int(x.ne(0).sum(1).max())]
        h = self.layer_norm(self.lstm(self.embedding(x))[0])
        if legacy:
            mean = h.mean(1)
        else:
            mask = x.ne(0).unsqueeze(-1)
            mean = (h * mask).sum(1) / mask.sum(1)
        z = self.fc(mean)
        if not self.training:
            return z, None
        logits = self.decoder_fc(self.decoder_lstm(h)[0])
        return z, F.cross_entropy(logits.transpose(1, 2), x, ignore_index=0)


@torch.sparse.check_sparse_tensor_invariants()
def adjacency(edges, index, device):
    pairs = [(index[a], index[b]) for a, b in edges]
    pairs += [(b, a) for a, b in pairs] + [(i, i) for i in range(len(index))]
    ij = torch.tensor(pairs, device=device).T
    scale = torch.bincount(ij[0]).float().rsqrt()
    return torch.sparse_coo_tensor(
        ij, scale[ij[0]] * scale[ij[1]], (len(index),) * 2, check_invariants=True
    ).coalesce()


class Conv(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.lin = nn.Linear(width, 64, bias=False)
        self.bias = nn.Parameter(torch.zeros(64))

    def forward(self, x, adj):
        return torch.sparse.mm(adj, self.lin(x)) + self.bias


class Graph(nn.Module):
    def __init__(self, n, link):
        super().__init__()
        self.pos_embedding = nn.Embedding(n, 16)
        self.conv1 = Conv(80)
        self.conv2 = Conv(64)
        if link:
            self.link_pred = nn.Linear(128, 1)

    def forward(self, x, adj):
        x = torch.cat([x, self.pos_embedding.weight], 1)
        h = F.relu(self.conv1(x, adj))
        return self.conv2(F.dropout(h, 0.2, self.training), adj)


class Model(nn.Module):
    def __init__(self, genes, smiles, n, link):
        super().__init__()
        self.gene_lstm = Sequence(genes)
        self.smiles_model = Sequence(smiles)
        self.gcn_model = Graph(n, link)
        self.fc = nn.Linear(192, 1)

    def scores(self, g, m, z):
        # The linear head separates into a gene term and a target term.
        a, b = self.fc.weight.split([64, 128], 1)
        return F.linear(g, a).T + F.linear(torch.cat([m, z], 1), b, self.fc.bias)
