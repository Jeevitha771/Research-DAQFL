"""DAQFL CPU reproduction. Run with --help for experiment settings."""
import os

# Small statevector matrices are faster without a BLAS thread pool.
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import argparse
import csv
import hashlib
import itertools
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
QUBITS = 4
DIM = 2**QUBITS
PAULIS = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
IDENTITY = np.eye(2)

# Fig. 3 uses a sequential CNOT ring, with wire 0 the most significant bit.
basis = np.arange(DIM)
destination = basis.copy()
for wire in range(QUBITS):
    control = QUBITS - 1 - wire
    target = QUBITS - 1 - ((wire + 1) % QUBITS)
    destination ^= ((destination >> control) & 1) << target
CNOT_ORDER = np.argsort(destination)
SHIFTS = np.vstack([np.zeros((1, 12)), np.eye(12) * np.pi / 2, -np.eye(12) * np.pi / 2])


def load_data(dataset):
    names = ("benign", "malignant") if dataset == "wdbc" else ("normal", "suspect", "pathological")
    path = ROOT / "data" / ("wdbc.data" if dataset == "wdbc" else "fetal_health.csv")
    with path.open(newline="", encoding="utf-8-sig") as file:
        rows = csv.reader(file)
        if dataset == "fetal":
            header = next(rows)
            if header[-1] != "fetal_health":
                raise ValueError("Expected fetal_health as the final column")
            records = [(row[:-1], int(float(row[-1])) - 1) for row in rows if row]
        else:
            records = [(row[2:], {"B": 0, "M": 1}[row[1]]) for row in rows if row]
    features, labels = zip(*records)
    x, y = np.array(features, dtype=float), np.array(labels)
    if x.shape != ((569, 30) if dataset == "wdbc" else (2126, 21)):
        raise ValueError(f"Unexpected benchmark shape: {x.shape}")
    if not np.isfinite(x).all() or not np.array_equal(np.unique(y), np.arange(len(names))):
        raise ValueError("Dataset contains invalid features or labels")
    return x, y, names, hashlib.sha256(path.read_bytes()).hexdigest()


def stratify(indices, y, fraction, rng):
    parts = []
    for label in np.unique(y[indices]):
        block = rng.permutation(indices[y[indices] == label])
        count = min(len(block) - 1, max(1, round(len(block) * fraction))) if len(block) >= 2 else 0
        parts.append((block[count:], block[:count]))
    return tuple(rng.permutation(np.concatenate(items)) for items in zip(*parts))


def partition(train, y, clients, scenario, rng):
    client_rows = [[] for _ in range(clients)]
    for label in np.unique(y):
        members = rng.permutation(train[y[train] == label])
        for i, block in enumerate(np.array_split(members, clients)):
            if scenario == "long-tail" and label != 0 and i < 2:
                block = block[:max(1, round(len(block) * 0.25))]
            client_rows[i].extend(block)
    return [rng.permutation(rows) for rows in client_rows]


def encode(x, train, client_rows, scenario, rng):
    # All experiments use a common train-only projection and a common wire layout.
    mean = x[train].mean(axis=0)
    scale = x[train].std(axis=0)
    scale[scale == 0] = 1
    z = (x - mean) / scale
    _, _, axes = np.linalg.svd(z[train], full_matrices=False)
    axes = axes[:DIM - 1]
    anchors = np.argmax(np.abs(axes), axis=1)
    axes *= np.sign(axes[np.arange(len(axes)), anchors])[:, None]

    def amplitudes(features):
        projected = features @ axes.T
        state = np.column_stack((np.ones(len(features)), projected))
        return state / np.linalg.norm(state, axis=1, keepdims=True)

    global_x = amplitudes(z)
    if scenario in ("iid", "long-tail"):
        return global_x, [global_x[rows] for rows in client_rows], [list(range(x.shape[1]))] * len(client_rows)
    common_fraction = {"low": 0.8, "middle": 0.5, "high": 0.2}[scenario]
    features = rng.permutation(x.shape[1])
    common_count = round(x.shape[1] * common_fraction)
    masks = [np.sort(np.r_[features[:common_count], personal]) for personal in
             np.array_split(features[common_count:], len(client_rows))]
    local_x = []
    for rows, mask in zip(client_rows, masks):
        masked = np.zeros((len(rows), x.shape[1]))
        masked[:, mask] = z[np.ix_(rows, mask)]
        local_x.append(amplitudes(masked))
    return global_x, local_x, [m.tolist() for m in masks]


def circuit(theta):
    """Return the unshifted or parameter-shifted Fig. 3 unitaries."""
    angles = theta.reshape(-1, QUBITS, 3)[..., None, None] / 2
    rotations = np.cos(angles) * IDENTITY - 1j * np.sin(angles) * PAULIS
    gates = rotations[:, :, 2] @ rotations[:, :, 1] @ rotations[:, :, 0]
    unitary = gates[:, 0]
    for wire in range(1, QUBITS):
        tensor = np.einsum("bij,bkl->bikjl", unitary, gates[:, wire])
        width = unitary.shape[1] * 2
        unitary = tensor.reshape(-1, width, width)
    return unitary[:, CNOT_ORDER, :]


def probabilities(theta, x, classes, gradients=False, readout="original"):
    parameters = theta + SHIFTS if gradients else theta[None, :]
    unitary = circuit(parameters)
    # Splitting real and imaginary parts avoids promoting the feature matrix to complex.
    real = unitary.real.copy() @ x.T
    imag = unitary.imag.copy() @ x.T
    outcomes = (real**2 + imag**2).reshape(len(parameters), 4, DIM // 4, len(x)).sum(axis=2)
    if classes == 2:
        probs = np.stack((outcomes[:, 0] + outcomes[:, 1], outcomes[:, 2] + outcomes[:, 3]), axis=-1)
    elif readout == "balanced":
        # Share the fourth outcome equally, preserving normalized probabilities.
        probs = (outcomes[:, :3] + outcomes[:, 3:4] / 3).transpose(0, 2, 1)
    else:
        probs = np.stack((outcomes[:, 0], outcomes[:, 1], outcomes[:, 2] + outcomes[:, 3]), axis=-1)
    return probs[0], (probs[1:13] - probs[13:]) / 2 if gradients else None


def margin(probs, y, classes):
    expected = np.eye(classes)[y]
    missing = np.maximum(0.0, 0.9 - probs)
    excess = np.maximum(0.0, probs - 0.1)
    loss = (expected * missing**2 + 0.5 * (1 - expected) * excess**2).sum(axis=1)
    derivative = -2 * expected * missing + (1 - expected) * excess
    return float(loss.mean()), derivative


def score(theta, x, y, classes, metrics=False, readout="original"):
    probs, _ = probabilities(theta, x, classes, readout=readout)
    pred = probs.argmax(axis=1)
    accuracy = float(np.mean(pred == y))
    if not metrics:
        return accuracy
    confusion = np.bincount(classes * y + pred, minlength=classes**2).reshape(classes, classes)
    totals = confusion.sum(axis=0) + confusion.sum(axis=1)
    f1 = np.divide(2 * confusion.diagonal(), totals, out=np.zeros(classes), where=totals != 0)
    return accuracy, float(f1.mean()), margin(probs, y, classes)[0], tuple(confusion.ravel())


def local_update(shared, x, y, classes, args, rng):
    theta = shared.copy()
    first = np.zeros_like(theta)
    second = np.zeros_like(theta)
    gradients = np.zeros_like(theta)
    for step in range(1, args.local_steps + 1):
        batch = rng.choice(len(y), min(len(y), args.batch_size), replace=False)
        probs, jacobian = probabilities(theta, x[batch], classes, gradients=True, readout=args.readout)
        _, derivative = margin(probs, y[batch], classes)
        gradient = np.einsum("sc,psc->p", derivative, jacobian) / len(batch)
        gradients += gradient
        first = 0.9 * first + 0.1 * gradient
        second = 0.999 * second + 0.001 * gradient**2
        theta -= args.lr * (first / (1 - 0.9**step)) / (np.sqrt(second / (1 - 0.999**step)) + 1e-8)
    if args.client_gradient == "sum":
        return theta, gradients
    return theta, gradients / args.local_steps


def run_condition(args, dataset, scenario, clients, out):
    rng = np.random.default_rng(args.seed)
    x, y, names, fingerprint = load_data(dataset)
    classes = len(names)
    train, test = stratify(np.arange(len(y)), y, 0.2, rng)
    rows = partition(train, y, clients, scenario, rng)
    assert len(np.unique(np.concatenate(rows))) == sum(map(len, rows))
    local_split = [stratify(np.arange(len(ids)), y[ids], 0.2, rng) for ids in rows]
    fit_rows = np.concatenate([ids[fit] for ids, (fit, _) in zip(rows, local_split)])
    val_rows = np.concatenate([ids[val] for ids, (_, val) in zip(rows, local_split)])
    global_x, local_x, masks = encode(x, fit_rows, rows, scenario, rng)
    initial = rng.uniform(-np.pi, np.pi, QUBITS * 3)
    sizes = np.array([len(fit) for fit, _ in local_split])
    label_counts = [np.bincount(y[ids], minlength=classes).tolist() for ids in rows]
    label_order = np.arange(classes)
    majority = np.argmax(np.bincount(y[fit_rows], minlength=classes))
    print(f"\n{dataset} / {scenario} / {clients} clients / {len(test)} test rows", flush=True)
    print(f"  Client class counts ({', '.join(names)}): {label_counts}", flush=True)
    meta = {
        "dataset_sha256": fingerprint, "dataset": dataset, "scenario": scenario,
        "clients": clients, "seed": args.seed, "labels": names, "numpy": np.__version__,
        "rounds": args.rounds, "local_steps": args.local_steps, "batch_size": args.batch_size,
        "local_lr": args.lr, "server_rate": args.server_rate, "equation_20": args.equation_20,
        "client_gradient": args.client_gradient, "readout": args.readout,
        "validation_only": args.validation_only,
        "client_masks": masks, "client_class_counts": label_counts,
        "client_train_sizes": sizes.tolist(),
        "client_validation_sizes": [len(val) for _, val in local_split],
        "unassigned_train_samples": len(train) - sum(map(len, rows)),
        "test_rows": test.tolist(), "client_rows": [ids.tolist() for ids in rows],
        "majority_test_accuracy": None if args.validation_only else float(np.mean(y[test] == majority)),
        "test_confusion_order": names,
    }
    folder = out / f"{dataset}_{scenario}_{clients}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "setup.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    records = []
    methods = ("DAQFL", "QFedAvg", "QFedSGD") if args.sensitivity else ("DAQFL", "QFedAvg")
    if args.daqfl_only:
        methods = ("DAQFL",)
    for method in methods:
        started = time.perf_counter()
        batches = np.random.default_rng(args.seed + 1)
        shared = initial.copy()
        for rnd in range(args.rounds + 1):
            weights = np.full(clients, np.nan)
            accuracies = np.full(clients, np.nan)
            if rnd:
                updates, gradients, accuracies = [], [], []
                for ids, encoded, (fit, val) in zip(rows, local_x, local_split):
                    theta, gradient = local_update(shared, encoded[fit], y[ids[fit]], classes, args, batches)
                    updates.append(theta)
                    gradients.append(gradient)
                    accuracies.append(score(theta, encoded[val], y[ids[val]], classes, readout=args.readout))
                if method == "DAQFL":
                    total = sum(accuracies)
                    weights = np.asarray(accuracies) / total if total else np.full(clients, 1 / clients)
                    scale = clients if args.equation_20 else 1
                    shared -= args.server_rate * (weights @ gradients) / scale
                elif method == "QFedSGD":
                    weights = np.full(clients, 1 / clients)
                    scale = clients if args.equation_20 else 1
                    shared -= args.server_rate * (weights @ gradients) / scale
                else:
                    weights = np.full(clients, 1 / clients) if args.sensitivity else sizes / sizes.sum()
                    shared = weights @ updates
                assert np.isclose(weights.sum(), 1)
            evaluation = val_rows if args.validation_only else test
            test_acc, f1, loss, confusion = score(
                shared, global_x[evaluation], y[evaluation], classes, metrics=True, readout=args.readout
            )
            train_acc = score(shared, global_x[fit_rows], y[fit_rows], classes, readout=args.readout)
            elapsed = time.perf_counter() - started
            records.append([method, rnd, train_acc, test_acc, f1, loss, elapsed,
                            *accuracies, *weights, *confusion])
            if rnd in (0, args.rounds) or rnd % max(1, args.rounds // 4) == 0:
                split = "validation" if args.validation_only else "test"
                print(f"  {method:7} round {rnd:3d}: {split} {test_acc:6.1%} | macro F1 {f1:6.1%} | {elapsed:.1f}s",
                      flush=True)
    fields = ["method", "round", "train_accuracy", "test_accuracy", "test_macro_f1", "test_loss", "seconds"]
    fields += [f"client_{i+1}_{metric}" for metric in ("accuracy", "weight") for i in range(clients)]
    fields += [f"test_true_{names[i]}_pred_{names[j]}" for i, j in itertools.product(label_order, repeat=2)]
    if args.validation_only:
        fields = [name.replace("test_", "validation_", 1) for name in fields]
    with (folder / "rounds.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(fields)
        writer.writerows(records)
    return [[dataset, scenario, clients, args.seed, row[0], *row[1:7]] for row in records if row[1] == args.rounds]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("wdbc", "fetal", "both"), default="both")
    parser.add_argument("--scenario", choices=("iid", "low", "middle", "high", "long-tail", "suite"), default="iid")
    parser.add_argument("--clients", type=int, choices=(2, 4, 8), default=4)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--local-steps", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--server-rate", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--equation-20", action="store_true")
    parser.add_argument("--readout", choices=("original", "balanced"), default="original")
    parser.add_argument("--client-gradient", choices=("mean", "sum"), default="mean")
    parser.add_argument("--validation-only", action="store_true", help="Score validation data instead of the holdout.")
    parser.add_argument("--daqfl-only", action="store_true", help="Skip baseline runs.")
    parser.add_argument("--sensitivity", action="store_true",
                        help="Add a uniform-weight gradient control and use uniform QFedAvg weights.")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "demo")
    args = parser.parse_args()
    if min(args.rounds, args.local_steps, args.batch_size) < 1 or not (
        0 < args.lr < np.inf and 0 < args.server_rate < np.inf
    ):
        parser.error("Iterations, batch size, and learning rates must be positive.")
    if args.scenario in ("low", "middle", "high") and args.clients != 4:
        parser.error("Feature heterogeneity uses four clients.")
    if args.scenario == "long-tail" and args.clients == 8:
        parser.error("Long-tailed experiments use two or four clients.")
    conditions = [(args.scenario, args.clients)] if args.scenario != "suite" else [
        ("iid", 2), ("iid", 4), ("iid", 8), ("low", 4), ("middle", 4),
        ("high", 4), ("long-tail", 2), ("long-tail", 4),
    ]
    datasets = ("wdbc", "fetal") if args.dataset == "both" else (args.dataset,)
    results = []
    for dataset, (scenario, clients) in itertools.product(datasets, conditions):
        results.extend(run_condition(args, dataset, scenario, clients, args.out))
    with (args.out / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        split = "validation" if args.validation_only else "test"
        writer.writerow(["dataset", "scenario", "clients", "seed", "method", "round", "train_accuracy",
                         f"{split}_accuracy", f"{split}_macro_f1", f"{split}_loss", "seconds"])
        writer.writerows(results)
    print(f"\nResults saved to {args.out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
