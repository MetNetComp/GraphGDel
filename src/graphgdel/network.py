"""GraphGDel sequence, graph and prediction modules for new fits."""

import torch
from torch import nn
from torch.nn import functional as F


def tokens(strings):
    vocab = {c: i + 1 for i, c in enumerate(sorted(set("".join(strings))))}
    seq = nn.utils.rnn.pad_sequence(
        [torch.tensor([vocab[c] for c in s]) for s in strings], batch_first=True
    )
    inverse = {i: c for c, i in vocab.items()}
    assert all(
        "".join(inverse[i] for i in row if i) == s
        for row, s in zip(seq.tolist(), strings)
    )
    return seq, vocab


class NetworkData:
    def __init__(self, data, device):
        self.genes = list(data.genes)
        self.nodes = list(data.smiles)
        self.targets = [n for n in self.nodes if n in data.labels]
        self.y = torch.tensor(
            [[float(x) for x in data.labels[t]] for t in self.targets],
            dtype=torch.float32,
        )
        self.protein, self.aa = tokens(data.genes.values())
        self.smiles, self.chars = tokens(data.smiles.values())
        index = {k: i for i, k in enumerate(self.nodes)}
        self.target_node = torch.tensor(
            [index[t] for t in self.targets], dtype=torch.long, device=device
        )
        n = len(self.nodes)
        A = torch.zeros(n, n)
        for a, b in data.edges:
            A[index[a], index[b]] = A[index[b], index[a]] = 1
        self.pos = A.nonzero().to(device)
        self.neg = ((A == 0) & ~torch.eye(n, dtype=torch.bool)).nonzero().to(device)
        A.fill_diagonal_(1)
        scale = A.sum(1).rsqrt()
        self.adj = (scale[:, None] * A * scale[None, :]).to(device)
        self.protein = self.protein.to(device)
        self.smiles = self.smiles.to(device)


class Branch(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.embedding = nn.Embedding(n + 1, 32, padding_idx=0)
        self.encoder = nn.LSTM(32, 64, batch_first=True)
        self.norm = nn.LayerNorm(64)
        self.decoder = nn.LSTM(64, 64, batch_first=True)
        self.readout = nn.Linear(64, n + 1)

    def encode(self, x):
        mask = x.ne(0).unsqueeze(-1)
        h = self.norm(self.encoder(self.embedding(x))[0])
        return (h * mask).sum(1) / mask.sum(1)

    def reconstruction(self, z, x):
        h = self.decoder(z[:, None, :].expand(-1, x.size(1), -1))[0]
        token = F.cross_entropy(
            self.readout(h).transpose(1, 2), x, ignore_index=0, reduction="none"
        )
        return (token.sum(1) / x.ne(0).sum(1)).mean()


class ProductHead(nn.Module):
    """Score pairwise products of the gene and the two target representations."""

    def __init__(self):
        super().__init__()
        self.output = nn.Linear(128, 1)

    def forward(self, features):
        metabolite, gene, graph = features.split(64, dim=-1)
        return self.output(torch.cat([gene * metabolite, gene * graph], dim=-1))


class GraphGDel(nn.Module):
    def __init__(self, d, variant="paper"):
        super().__init__()
        self.gene = Branch(len(d.aa))
        self.meta = Branch(len(d.chars))
        self.position = nn.Parameter(torch.randn(len(d.nodes), 16) * 0.1)
        self.conv1 = nn.Linear(80, 64)
        self.conv2 = nn.Linear(64, 64)
        self.link = nn.Linear(128, 1)
        self.pred = nn.Linear(192, 1)
        if variant == "product":
            with torch.random.fork_rng(devices=[]):
                self.pred = ProductHead()
        elif variant != "paper":
            raise ValueError("Unknown model variant")

    def graph(self, d, m):
        h = F.relu(self.conv1(d.adj @ torch.cat([m, self.position], 1)))
        return self.conv2(d.adj @ F.dropout(h, 0.2, self.training))

    def losses(self, d, t, g, offset=None):
        x = d.protein[g]
        x = x[:, : int(x.ne(0).sum(1).max())]
        h = self.gene.encode(x)
        m = self.meta.encode(d.smiles)
        z = self.graph(d, m)
        i = d.target_node[t]
        logits = self.pred(torch.cat([m[i], h, z[i]], 1)).flatten()
        if offset is not None:
            logits = logits + offset[g]
        neg = d.neg[torch.randperm(len(d.neg), device=d.neg.device)[: len(d.pos)]]
        edges = torch.cat([d.pos, neg])
        link = self.link(z[edges].flatten(1)).flatten()
        return torch.stack(
            [
                self.gene.reconstruction(h, x),
                self.meta.reconstruction(m[i], d.smiles[i]),
                F.binary_cross_entropy_with_logits(
                    link,
                    (
                        torch.arange(len(edges), device=edges.device) < len(d.pos)
                    ).float(),
                ),
                F.binary_cross_entropy_with_logits(logits, d.y[t, g].to(logits.device)),
            ]
        )

    @torch.no_grad()
    def predict(self, d, t):
        """Score a list of node indices, including unlabeled nodes."""
        self.eval()

        def encode_batches(branch, rows):
            vectors = []
            for batch in rows.split(32):
                width = int(batch.ne(0).sum(1).max())
                vectors.append(branch.encode(batch[:, :width]))
            return torch.cat(vectors)

        h = encode_batches(self.gene, d.protein)
        m = encode_batches(self.meta, d.smiles)
        z = self.graph(d, m)
        return torch.stack(
            [
                self.pred(
                    torch.cat([m[i].expand_as(h), h, z[i].expand_as(h)], 1)
                ).flatten()
                for i in t
            ]
        )


def balanced(d, train, rng, protect=False):
    """Sample both states per gene and trim the larger global pool."""
    pool = [[], []]
    variable = set()
    for g in range(len(d.genes)):
        groups = [[t for t in train if d.y[t, g].item() == y] for y in (0, 1)]
        if all(groups):
            variable.add(g)
        n = min(map(len, groups)) or max(map(len, groups))
        for y, rows in enumerate(groups):
            rng.shuffle(rows)
            pool[y].extend((t, g) for t in rows[:n])
    n = min(map(len, pool))
    if not n:
        raise ValueError("Training labels must contain both states")
    out = []
    for rows in pool:
        rng.shuffle(rows)
        chosen = rows[:n]
        if protect:
            # Replace redundant entries in the larger pool without changing its size.
            missing = variable - {g for _, g in chosen}
            seen = set()
            free = []
            for ix, (_, g) in enumerate(chosen):
                if g not in variable or g in seen:
                    free.append(ix)
                seen.add(g)
            for t, g in rows[n:]:
                if g in missing:
                    chosen[free.pop()] = (t, g)
                    missing.remove(g)
            assert not missing
        out.extend(chosen)
    assert set(t for t, g in out) <= set(train) and len(out) == len(set(out))
    return out
