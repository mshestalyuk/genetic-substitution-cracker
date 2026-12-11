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
from corpus import ALPHABET, load_corpus, normalize
from genetic_algorithm import crack, decrypt, key_to_string
from ngram import NgramModel


def letter_accuracy(plaintext: str, recovered: str) -> float:
    return sum(a == b for a, b in zip(plaintext, recovered)) / len(plaintext)


def show_result(model: NgramModel, plaintext: str, ciphertext: str, key: list[int]) -> None:
    # The true key is read off the plaintext/ciphertext pair; letters missing
    # from the ciphertext have no known mapping and are shown as ".".
    true_key = dict(zip(ciphertext, plaintext))
    found = key_to_string(key)
    print(f"  ciphertext letter: {ALPHABET}")
    print(f"  true plaintext:    {''.join(true_key.get(c, '.') for c in ALPHABET)}")
    print(f"  found plaintext:   {found}")
    print(f"  wrong:             {''.join(' ' if true_key.get(c, f) == f else '^' for c, f in zip(ALPHABET, found))}")
    print(f"  fitness of the true plaintext: {model.score(plaintext):.1f}")
    print(f"  original:  {plaintext[:60]}")
    print(f"  recovered: {decrypt(ciphertext, key)[:60]}")


def benchmark(model: NgramModel, test_text: str, runs: int, length: int, out: str, tries: int, verbose: int) -> None:
    accuracies = []
    with open(out, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["run", "accuracy", "seconds"])
        for run in range(runs):
            start = random.randrange(len(test_text) - length)
            plaintext = test_text[start : start + length]
            ciphertext = SubstitutionCipher("monoalphabetic").cipher(plaintext)
            if verbose:
                print(f"run {run}, ciphertext: {ciphertext[:60]}...")

            started = time.perf_counter()
            key = crack(ciphertext, model, tries=tries, verbose=verbose)
            seconds = time.perf_counter() - started

            if verbose:
                show_result(model, plaintext, ciphertext, key)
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
    crack_parser.add_argument("--verbose", "-v", action="count", default=0, help="-v: best text of every try, -vv: also every 10th generation")
    crack_parser.add_argument("--tries", type=int, default=6, help="independent GA runs; the best key wins")

    benchmark_parser = sub.add_parser("benchmark", help="crack random excerpts of test texts")
    benchmark_parser.add_argument("model")
    benchmark_parser.add_argument("test", nargs="+")
    benchmark_parser.add_argument("--runs", type=int, default=20)
    benchmark_parser.add_argument("--length", type=int, default=500)
    benchmark_parser.add_argument("--seed", type=int, default=0)
    benchmark_parser.add_argument("--out", default="data/benchmark.csv")
    benchmark_parser.add_argument("--verbose", "-v", action="count", default=0, help="-v: tries, keys and texts, -vv: also every 10th generation")
    benchmark_parser.add_argument("--tries", type=int, default=6, help="independent GA runs; the best key wins")

    args = parser.parse_args()
    if args.command == "encrypt":
        print(SubstitutionCipher("monoalphabetic").cipher(normalize(args.text)))
    elif args.command == "crack":
        model = NgramModel.load(args.model)
        print(decrypt(args.ciphertext, crack(args.ciphertext, model, tries=args.tries, verbose=args.verbose)))
    else:
        # The cipher keys, the excerpts and DEAP all use the global random module.
        random.seed(args.seed)
        model = NgramModel.load(args.model)
        benchmark(model, load_corpus(args.test), args.runs, args.length, args.out, args.tries, args.verbose)


if __name__ == "__main__":
    main()
