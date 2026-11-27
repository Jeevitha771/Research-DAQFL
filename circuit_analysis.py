"""Estimate expressibility, entanglement and output-state noise sensitivity."""
import argparse
import csv
from pathlib import Path

from daqfl import DIM, QUBITS, circuit, np


def states(rng, samples):
    blocks = []
    for start in range(0, samples, 512):
        count = min(512, samples - start)
        angles = rng.uniform(-np.pi, np.pi, (count, 3 * QUBITS))
        blocks.append(circuit(angles)[:, :, 0])
    return np.concatenate(blocks)


def metrics(psi, other, bins):
    fidelity = np.abs(np.sum(psi.conj() * other, axis=1)) ** 2
    frequencies, edges = np.histogram(fidelity, bins=bins, range=(0, 1))
    empirical = frequencies / len(fidelity)
    # Haar fidelity CDF for complex pure states in dimension DIM.
    haar = (1 - edges[:-1]) ** (DIM - 1) - (1 - edges[1:]) ** (DIM - 1)
    present = empirical > 0
    kl = np.sum(empirical[present] * np.log(empirical[present] / haar[present]))
    tensor = psi.reshape((-1,) + (2,) * QUBITS)
    purities = []
    for wire in range(QUBITS):
        split = np.moveaxis(tensor, wire + 1, 1).reshape(-1, 2, DIM // 2)
        reduced = split @ split.conj().transpose(0, 2, 1)
        purities.append(np.sum(np.abs(reduced) ** 2, axis=(1, 2)))
    return float(kl), float(2 * (1 - np.mean(purities)))


def output_fidelity(psi, channels, probability):
    root = np.sqrt(probability)
    keep = np.sqrt(1 - probability)
    identity = np.eye(2)
    operators = {
        "bit_flip": (keep * identity, root * np.array([[0, 1], [1, 0]])),
        "phase_flip": (keep * identity, root * np.diag([1, -1])),
        "amplitude_damping": (np.diag([1, keep]), root * np.array([[0, 1], [0, 0]])),
    }
    density = psi[:, :, None] * psi[:, None, :].conj()
    for channel in channels:
        for wire in range(QUBITS):
            left = np.eye(2**wire)
            right = np.eye(2**(QUBITS - wire - 1))
            kraus = [np.kron(np.kron(left, k), right) for k in operators[channel]]
            density = sum(k @ density @ k.conj().T for k in kraus)
    assert np.allclose(np.trace(density, axis1=1, axis2=2), 1)
    fidelity = np.einsum("bi,bij,bj->b", psi.conj(), density, psi).real
    assert np.all((fidelity >= -1e-12) & (fidelity <= 1 + 1e-12))
    return float(fidelity.mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pairs", type=int, default=10000)
    parser.add_argument("--bins", type=int, default=50)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "results" / "circuit")
    args = parser.parse_args()
    if args.pairs < 256 or args.bins < 2:
        parser.error("Use at least 256 pairs and two fidelity bins.")
    rng = np.random.default_rng(args.seed)
    psi, other = states(rng, args.pairs), states(rng, args.pairs)
    kl, entanglement = metrics(psi, other, args.bins)
    print(f"Haar fidelity KL divergence: {kl:.4f}")
    print(f"Mean Meyer–Wallach entanglement: {entanglement:.4f}")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "circuit-metrics.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["seed", "state_pairs", "fidelity_bins", "haar_kl", "mean_meyer_wallach"])
        writer.writerow([args.seed, args.pairs, args.bins, kl, entanglement])
    channels = ("bit_flip", "phase_flip", "amplitude_damping")
    with (args.out / "noise-fidelity.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["seed", "states", "channels", "per_wire_probability", "mean_fidelity"])
        for combination in [(name,) for name in channels] + [channels]:
            for probability in (0, 0.01, 0.05, 0.1):
                fidelity = output_fidelity(psi[:256], combination, probability)
                if probability == 0:
                    assert np.isclose(fidelity, 1)
                writer.writerow([args.seed, 256, "+".join(combination), probability, fidelity])


if __name__ == "__main__":
    main()
