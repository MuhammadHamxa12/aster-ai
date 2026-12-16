"""Numerical checks and the reproducible causal Transformer exercise."""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def maths():
    def softmax(scores):
        e = np.exp(scores - scores.max())
        return e / e.sum()

    keys = np.array([[2, 0], [0, 0], [0, 1]])
    weights = softmax(np.array([1, 1]) @ keys.T / math.sqrt(2))
    result = weights @ np.array([[1, 0], [0, 1], [1, 1]])

    def loss(w):
        return -np.log(softmax(np.array([2*w, 3, 2]))[0])

    gradient = (loss(2.501) - loss(2.499)) / 0.002
    probabilities = softmax(np.array([5., 3., 2.]))
    assert np.isclose(gradient, 2 * (probabilities[0] - 1))
    return dict(attention=weights.tolist(), value=result.tolist(), probabilities=probabilities.tolist(),
                gradient=float(gradient), before=float(loss(2.5)), after=float(loss(2.5 - 0.1 * gradient)),
                raw_7b_GB={bits: 7 * bits / 8 for bits in (32, 16, 8, 4)})


class TinyLM(nn.Module):
    def __init__(self, size=8, context=6, position="learned"):
        super().__init__()
        self.token = nn.Embedding(size, 16)
        if position == "learned":
            self.pos = nn.Embedding(context, 16)
        else:
            angles = torch.arange(context)[:, None] / 10000 ** (torch.arange(0, 16, 2) / 16)
            table = torch.stack([angles.sin(), angles.cos()], dim=-1).flatten(1)
            self.pos = nn.Embedding.from_pretrained(table, freeze=True)
        self.block = nn.TransformerEncoderLayer(16, 2, 32, dropout=0., batch_first=True,
                                                activation="gelu", norm_first=True)
        self.out = nn.Sequential(nn.LayerNorm(16), nn.Linear(16, size))

    def forward(self, ids):
        t = ids.size(1)
        h = self.token(ids) + self.pos(torch.arange(t, device=ids.device))
        mask = torch.ones(t, t, dtype=torch.bool, device=ids.device).triu(1)
        return self.out(self.block(h, src_mask=mask, src_key_padding_mask=ids.eq(0)))


def capitals(expanded=False):
    torch.manual_seed(7)
    pairs = [("Pakistan", "Islamabad")]
    if expanded:
        pairs += [("Japan", "Tokyo"), ("France", "Paris"), ("Kenya", "Nairobi")]
    words = "PAD Pakistan ka capital Islamabad hai EOS BOS".split()
    if expanded:
        words += [w for pair in pairs[1:] for w in pair] + ["ki", "rajdhani"]
    ids = torch.tensor([[7, words.index(country), 2, 3, words.index(city), 5, 6] for country, city in pairs])
    x, y = ids[:, :-1], ids[:, 1:]
    model = TinyLM(len(words), position="sinusoidal" if expanded else "learned")
    opt = torch.optim.AdamW(model.parameters(), lr=.01)
    losses = {}
    for step in range(101):
        opt.zero_grad()
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=0)
        if step in (0, 10, 100):
            losses[step] = loss.item()
        if step == 100:
            break
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
    model.eval()
    with torch.no_grad():
        def predict(prompt):
            return [words[i] for i in model(prompt)[:, -1].argmax(-1).tolist()]

        report = dict(losses=losses, predictions=predict(x[:, :4]), expected=[city for _, city in pairs])
        if expanded:
            novel = x[:, :4].clone()
            novel[:, 2:] = torch.tensor([words.index("ki"), words.index("rajdhani")])
            report["unseen_wording"] = predict(novel)
        return report
