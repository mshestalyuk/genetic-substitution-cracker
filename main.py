"""Encrypt a text, crack a ciphertext or benchmark the attack.

    python main.py encrypt "Litwo! Ojczyzno moja!"
    python main.py crack data/pl_quadgrams.json "<ciphertext>"
    python main.py benchmark data/pl_quadgrams.json data/corpus/test --runs 20
"""

import argparse
import csv
import random
import statistics
import time

from cipher import SubstitutionCipher
from corpus import load_corpus, normalize
from genetic_algorithm import crack, decrypt
from ngram import NgramModel


def letter_accuracy(plaintext: str, recovered: str) -> float:
    return sum(a == b for a, b in zip(plaintext, recovered)) / len(plaintext)


def benchmark(model: NgramModel, test_text: str, runs: int, length: int, out: str) -> None:
    accuracies = []
    with open(out, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["run", "accuracy", "seconds"])
        for run in range(runs):
            start = random.randrange(len(test_text) - length)
            plaintext = test_text[start : start + length]
            ciphertext = SubstitutionCipher("monoalphabetic").cipher(plaintext)

            started = time.perf_counter()
            key = crack(ciphertext, model)
            seconds = time.perf_counter() - started

            accuracy = letter_accuracy(plaintext, decrypt(ciphertext, key))
            accuracies.append(accuracy)
            writer.writerow([run, accuracy, round(seconds, 2)])
            print(f"run {run}: {accuracy:.1%} in {seconds:.1f}s")

    solved = sum(accuracy > 0.95 for accuracy in accuracies)
    print(f"mean {statistics.mean(accuracies):.1%}, median {statistics.median(accuracies):.1%}, "
          f">95% in {solved}/{runs} runs; saved {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    encrypt_parser = sub.add_parser("encrypt", help="encrypt a text with a random key (letters only)")
    encrypt_parser.add_argument("text")

    crack_parser = sub.add_parser("crack", help="recover the plaintext of a ciphertext")
    crack_parser.add_argument("model")
    crack_parser.add_argument("ciphertext")

    benchmark_parser = sub.add_parser("benchmark", help="crack random excerpts of test texts")
    benchmark_parser.add_argument("model")
    benchmark_parser.add_argument("test", nargs="+")
    benchmark_parser.add_argument("--runs", type=int, default=20)
    benchmark_parser.add_argument("--length", type=int, default=500)
    benchmark_parser.add_argument("--seed", type=int, default=0)
    benchmark_parser.add_argument("--out", default="data/benchmark.csv")

    args = parser.parse_args()
    if args.command == "encrypt":
        print(SubstitutionCipher("monoalphabetic").cipher(normalize(args.text)))
    elif args.command == "crack":
        model = NgramModel.load(args.model)
        print(decrypt(args.ciphertext, crack(args.ciphertext, model)))
    else:
        # The cipher keys, the excerpts and DEAP all use the global random module.
        random.seed(args.seed)
        benchmark(NgramModel.load(args.model), load_corpus(args.test), args.runs, args.length, args.out)


if __name__ == "__main__":
    main()
