"""Single-device numerical checks for training and partitioning strategies."""

import torch
from torch.nn import functional as F


def optimizer_comparison():
    results = {}
    for name, cls, kwargs in [
        ("sgd", torch.optim.SGD, {}),
        ("momentum", torch.optim.SGD, {"momentum": .9}),
        ("rmsprop", torch.optim.RMSprop, {}),
        ("adam", torch.optim.Adam, {}),
        ("adamw", torch.optim.AdamW, {}),
        ("adafactor", torch.optim.Adafactor, {}),
    ]:
        weight = torch.nn.Parameter(torch.ones(2, 2))
        optimizer = cls([weight], lr=.01, **kwargs)
        for _ in range(5):
            optimizer.zero_grad()
            weight.square().mean().backward()
            optimizer.step()
        results[name] = float(weight.detach().square().mean())
    return results


def systems_checks():
    # Use a separate RNG so diagnostic probes do not change training results.
    g = torch.Generator().manual_seed(7)
    q, k, v = torch.randn(3, 1, 2, 12, 8, generator=g)
    offsets = torch.arange(12)[:, None] - torch.arange(12)
    # Attend to a local causal window plus the first token of each sequence.
    keep = offsets.ge(0) & (offsets.lt(3) | torch.arange(12).eq(0))
    masked = F.scaled_dot_product_attention(q, k, v, attn_mask=keep)
    sparse = torch.cat([
        F.scaled_dot_product_attention(q[:, :, i:i+1], k[:, :, row], v[:, :, row])
        for i, row in enumerate(keep)
    ], dim=2)
    torch.testing.assert_close(sparse, masked)

    # Column-sharded projection followed by a row-sharded projection.
    x = torch.randn(6, 4, generator=g)
    a = torch.randn(4, 8, generator=g)
    b = torch.randn(8, 3, generator=g)
    full = F.silu(x @ a) @ b
    shards = zip(a.chunk(2, dim=1), b.chunk(2, dim=0))
    split = sum(F.silu(x @ left) @ right for left, right in shards)
    torch.testing.assert_close(split, full)
    # Microbatches traversing two stages. This checks the math on one CPU.
    stage_one = [F.silu(part @ a) for part in x.chunk(3)]
    torch.testing.assert_close(torch.cat([part @ b for part in stage_one]), full)

    # Top-1 routing partitions tokens between two experts. Scatter outputs
    # back to the original positions and compare with dense selection.
    route = (x[:, 0] > 0).long()
    experts = torch.randn(2, 4, 3, generator=g)
    combined = torch.empty_like(full)
    for idx, expert in enumerate(experts):
        selected = route.eq(idx)
        combined[selected] = x[selected] @ expert
    torch.testing.assert_close(combined, (x[:, None] @ experts[route]).squeeze(1))

    # Unequal numbers of valid targets must contribute in proportion to their size.
    targets = torch.tensor([1, 0, -100, 2, 0, 2])
    w = a[:, :3].clone().requires_grad_()
    F.cross_entropy(x @ w, targets).backward()
    expected = w.grad.clone()
    w.grad = None
    for features, labels in zip(x.chunk(2), targets.chunk(2)):
        (F.cross_entropy(features @ w, labels, reduction="sum") / targets.ne(-100).sum()).backward()
    torch.testing.assert_close(w.grad, expected)
    return dict(sparse_pairs=keep.sum().item(), full_pairs=keep.numel(),
                max_shard_error=(split-full).abs().max().item(),
                max_gradient_error=(w.grad-expected).abs().max().item(),
                optimizer_losses=optimizer_comparison())
