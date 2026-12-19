"""Reproduce the paired recall bootstrap interval for the IVANO-04 test."""

import argparse

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gained", type=int, required=True, help="Person images detected only by the selected LUT.")
    parser.add_argument("--lost", type=int, required=True, help="Person images detected only by the reference.")
    parser.add_argument("--seed", type=int, default=20261107, help="Random seed (default: %(default)s).")
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be nonnegative.")

    samples = 2_000
    if min(args.gained, args.lost) < 0 or args.gained + args.lost > samples:
        parser.error("The counts must be nonnegative and sum to at most 2,000.")

    counts = np.array([args.lost, samples - args.gained - args.lost, args.gained])
    rng = np.random.default_rng(args.seed)
    draws = rng.multinomial(samples, counts / samples, size=10_000)
    differences = (draws[:, 2] - draws[:, 0]) / samples * 100
    lower, upper = np.quantile(differences, [0.025, 0.975])
    print(f"[{lower:.2f}, {upper:.2f}] pp")


if __name__ == "__main__":
    main()
