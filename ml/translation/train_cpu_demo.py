"""Train a small character-level causal Transformer with NumPy on a CPU."""

import argparse
import json
from pathlib import Path

import numpy as np

from .data import load_splits

END, UNKNOWN = 0, 1
WIDTH = 24


def passage(example):
    request = example.writing_request(auto_source=True)
    turns = "".join(f"User: {user}\nAssistant: {answer}\n" for user, answer in request.history)
    return f"{turns}User: {request.text}\nAssistant: "


def tokenize(text, vocabulary):
    return [vocabulary.get(character, UNKNOWN) for character in text]


def encode(example, vocabulary):
    prompt = tokenize(passage(example), vocabulary)
    tokens = np.array(prompt + tokenize(example.reference, vocabulary) + [END])
    return tokens[:-1], tokens[1:], len(prompt) - 1


def softmax(values):
    exponentials = np.exp(values - values.max(axis=-1, keepdims=True))
    return exponentials / exponentials.sum(axis=-1, keepdims=True)


class CharacterTransformer:
    def __init__(self, vocabulary_size, context_length, rng, *, width=WIDTH):
        def weight(rows, columns):
            return (rng.standard_normal((rows, columns), dtype=np.float32) / np.sqrt(rows)).astype(np.float32)

        self.weights = {
            "embedding": weight(vocabulary_size, width),
            "position": weight(context_length, width) * 0.2,
            "query": weight(width, width),
            "key": weight(width, width),
            "value": weight(width, width),
            "attention": weight(width, width),
            "expand": weight(width, width * 2),
            "project": weight(width * 2, width),
            "output": weight(width, vocabulary_size),
            "bias": np.zeros(vocabulary_size, dtype=np.float32),
        }
        self.causal = np.tril(np.ones((context_length, context_length), dtype=bool))
        self.scale = np.float32(width ** -0.5)

    def forward(self, tokens):
        w = self.weights
        hidden = w["embedding"][tokens] + w["position"][:len(tokens)]
        query, key, value = (hidden @ w[name] for name in ("query", "key", "value"))
        similarities = (query @ key.T) * self.scale
        mask = self.causal[:len(tokens), :len(tokens)]
        attention = softmax(np.where(mask, similarities, -np.inf))
        context = attention @ value
        residual = hidden + context @ w["attention"]
        expanded = residual @ w["expand"]
        activated = np.maximum(expanded, 0)
        features = residual + activated @ w["project"]
        logits = features @ w["output"] + w["bias"]
        return logits, (hidden, query, key, value, attention, context, residual, expanded, activated, features)

    def loss(self, row, *, gradients=False):
        tokens, targets, start = row
        logits, cache = self.forward(tokens)
        indices = np.arange(len(targets) - start)
        targets = targets[start:]
        probabilities = softmax(logits[start:])
        cross_entropy = -np.log(np.maximum(probabilities[indices, targets], 1e-30)).mean()
        if not gradients:
            return float(cross_entropy)
        probabilities[indices, targets] -= 1
        d_logits = np.zeros_like(logits)
        d_logits[start:] = probabilities / len(targets)
        return float(cross_entropy), self.backward(tokens, cache, d_logits)

    def backward(self, tokens, cache, d_logits):
        w = self.weights
        hidden, query, key, value, attention, context, residual, expanded, activated, features = cache
        gradient = {"output": features.T @ d_logits, "bias": d_logits.sum(axis=0)}
        d_features = d_logits @ w["output"].T
        gradient["project"] = activated.T @ d_features
        d_expanded = (d_features @ w["project"].T) * (expanded > 0)
        gradient["expand"] = residual.T @ d_expanded
        d_residual = d_features + d_expanded @ w["expand"].T
        gradient["attention"] = context.T @ d_residual
        d_context = d_residual @ w["attention"].T
        d_attention = d_context @ value.T
        d_similarity = attention * (d_attention - (d_attention * attention).sum(axis=-1, keepdims=True))
        d_hidden = d_residual
        for name, delta in (
            ("query", d_similarity @ key * self.scale),
            ("key", d_similarity.T @ query * self.scale),
            ("value", attention.T @ d_context),
        ):
            gradient[name] = hidden.T @ delta
            d_hidden = d_hidden + delta @ w[name].T
        gradient["position"] = np.zeros_like(w["position"])
        gradient["position"][:len(tokens)] = d_hidden
        gradient["embedding"] = np.zeros_like(w["embedding"])
        np.add.at(gradient["embedding"], tokens, d_hidden)
        return gradient


def train(model, rows, epochs, rng, *, learning_rate=0.003, progress=None):
    first = {name: np.zeros_like(weight) for name, weight in model.weights.items()}
    second = {name: np.zeros_like(weight) for name, weight in model.weights.items()}
    best_loss = float("inf")
    step = 0
    metrics = []
    for epoch in range(1, epochs + 1):
        for index in rng.permutation(len(rows["train"])):
            _, gradients = model.loss(rows["train"][index], gradients=True)
            step += 1
            for name, weight in model.weights.items():
                gradient = gradients[name]
                first[name] = 0.9 * first[name] + 0.1 * gradient
                second[name] = 0.999 * second[name] + 0.001 * gradient ** 2
                weight -= learning_rate * (first[name] / (1 - 0.9 ** step)) / (
                    np.sqrt(second[name] / (1 - 0.999 ** step)) + 1e-8
                )
        validation = average_loss(model, rows["validation"])
        metrics.append({
            "epoch": epoch, "train_loss": average_loss(model, rows["train"]), "validation_loss": validation,
        })
        if progress:
            progress(metrics[-1])
        if validation < best_loss:
            best_loss = validation
            best_weights = {name: weight.copy() for name, weight in model.weights.items()}
            best_epoch = epoch
    model.weights = best_weights
    return metrics, best_epoch


def average_loss(model, rows):
    return sum(model.loss(row) for row in rows) / len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("ml/translation/examples"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    examples = load_splits(args.data_dir)
    characters = sorted(set("".join(passage(row) + row.reference for row in examples["train"])))
    vocabulary = {character: index for index, character in enumerate(characters, 2)}
    rows = {name: [encode(row, vocabulary) for row in split] for name, split in examples.items()}
    context = max(256, max(len(row[0]) for row in rows["train"] + rows["validation"]))
    if any(len(row[0]) > context for row in rows["test"]):
        parser.error("A test sequence exceeds the demo model's context.")
    rng = np.random.default_rng(args.seed)
    model = CharacterTransformer(len(vocabulary) + 2, context, rng)
    args.output.mkdir(parents=True, exist_ok=False)
    initial = {name: average_loss(model, rows[name]) for name in ("train", "validation")}
    epochs, best_epoch = train(model, rows, args.epochs, rng)
    report = {
        "seed": args.seed,
        "parameters": int(sum(weight.size for weight in model.weights.values())),
        "split_sizes": {name: len(rows[name]) for name in rows},
        "initial_loss": initial,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "test_loss_at_best_epoch": average_loss(model, rows["test"]),
    }
    np.savez(args.output / "weights.npz", **model.weights)
    (args.output / "tokenizer.json").write_text(json.dumps(vocabulary, ensure_ascii=False), encoding="utf-8")
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Trained {report['parameters']:,} parameters. Validation loss at best epoch: {epochs[best_epoch - 1]['validation_loss']:.3f}.")


if __name__ == "__main__":
    main()
