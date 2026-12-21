"""Comprehensive benchmark suite for the genetic substitution cracker.

Runs paired experiments comparing:
  1. n-gram orders (n = 1, 2, 3, 4) vs. baselines (lab1 count_letters
     frequency-rank, lab1 affine brute-force, equal-budget swap hill climbing)
     across short/medium/long texts (25 / 100 / 500 chars).
  2. Ciphertext length sweep (25, 50, 75, 100, 150, 200, 300, 500, 1000 chars).
  3. Crossover strategies: OX (ordered), PMX, and mutation-only ablation,
     with per-generation convergence curves.
  4. Hyperparameter sweeps at L=500, n=4:
       - cxpb / mutpb balance (for both OX and PMX)
       - swap_probability (indpb)
       - tournament_size
       - (population_size, generations, tries) at fixed ~270k eval budget
  5. Affine-cipher sanity check showing lab1's affine brute-force works on
     affine ciphertexts and fails on general monoalphabetic ciphertexts.

All outputs (CSVs and JSON convergence traces) are written to data/benchmarks/.
Existing project modules and lab1/main.py are imported read-only and unmodified.

Usage:
    python3 benchmark_suite.py                    # run everything
    python3 benchmark_suite.py --only ngrams      # run one experiment
    python3 benchmark_suite.py --workers 12
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import multiprocessing as mp
import random
import statistics
import time
from pathlib import Path

from deap import algorithms, tools

from cipher import SubstitutionCipher
from corpus import ALPHABET, load_corpus
from genetic_algorithm import KEY_LENGTH, build_toolbox, decrypt, random_key
from main import letter_accuracy
from ngram import NgramModel

OUT_DIR = Path("data/benchmarks")
TEST_CORPUS_DIR = Path("data/corpus/test")
MODEL_PATHS = {n: Path(f"data/pl_{n}grams.json") for n in (1, 2, 3, 4)}
LAB1_PATH = Path("/home/bartosz/College/semester-2/advanced-cryptography/lab1/main.py")

MASTER_SEED = 42
SAFE_MARGIN = 500  # skip ISBN/title metadata at start of concatenated test books
AFFINE_VALID_A = [1, 3, 5, 7, 9, 11, 15, 17, 19, 21, 23, 25]

# Shared globals populated before forking worker pool (copy-on-write, zero pickling)
_MODELS: dict[int, NgramModel] = {}
_CORPUS_FREQ_ORDER: str = ""
_TEST_TEXT: str = ""
_LAB1 = None


def _load_lab1():
    spec = importlib.util.spec_from_file_location("lab1_main", LAB1_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _init_globals() -> None:
    global _MODELS, _CORPUS_FREQ_ORDER, _TEST_TEXT, _LAB1
    if not _MODELS:
        _MODELS = {n: NgramModel.load(p) for n, p in MODEL_PATHS.items()}
        unigram_counts = _MODELS[1].counts
        _CORPUS_FREQ_ORDER = "".join(
            sorted(ALPHABET, key=lambda ch: (-unigram_counts.get(ch, 0), ch))
        )
    if not _TEST_TEXT:
        _TEST_TEXT = load_corpus([TEST_CORPUS_DIR])
    if _LAB1 is None:
        _LAB1 = _load_lab1()


# ---------------------------------------------------------------------------
# Paired test-case generation (deterministic across experiments)
# ---------------------------------------------------------------------------

def make_instances(length: int, count: int, *, affine: bool = False) -> list[dict]:
    """Generate ``count`` reproducible (plaintext, ciphertext, seed) dicts."""
    _init_globals()
    rng = random.Random(MASTER_SEED * 10000 + length + (500000 if affine else 0))
    max_start = len(_TEST_TEXT) - length - SAFE_MARGIN
    instances = []
    for run_id in range(count):
        start = rng.randrange(SAFE_MARGIN, max_start)
        plaintext = _TEST_TEXT[start : start + length]
        if affine:
            a = rng.choice(AFFINE_VALID_A)
            b = rng.randrange(KEY_LENGTH)
            ciphertext = _encode_affine_fixed(plaintext, a, b)
            true_key = [(pow(a, -1, 26) * (x - b)) % 26 for x in range(26)]
        else:
            key_rng = random.Random(rng.randrange(1 << 30))
            state = random.getstate()
            random.seed(key_rng.randrange(1 << 30))
            ciphertext = SubstitutionCipher("monoalphabetic").cipher(plaintext)
            random.setstate(state)
            true_key = None
        run_seed = rng.randrange(1 << 30)
        instances.append(
            {
                "run_id": run_id,
                "length": length,
                "start": start,
                "plaintext": plaintext,
                "ciphertext": ciphertext,
                "unique_letters": len(set(ciphertext)),
                "seed": run_seed,
                "affine": affine,
                "true_key": true_key,
            }
        )
    return instances


# ---------------------------------------------------------------------------
# Baselines (using lab1/main.py + equal-budget swap hill climbing)
# ---------------------------------------------------------------------------

def _encode_affine_fixed(plaintext: str, a: int, b: int) -> str:
    """Affine encryption fixing lab1/main.py's missing +97 offset."""
    table = str.maketrans(
        ALPHABET, "".join(chr(((a * x + b) % 26) + 97) for x in range(26))
    )
    return plaintext.translate(table)


def _decode_affine_key(a: int, b: int) -> list[int]:
    a_inv = pow(a, -1, 26)
    return [(a_inv * (x - b)) % 26 for x in range(26)]


def solve_lab1_freq_rank(ciphertext: str, model: NgramModel) -> tuple[list[int], int, float]:
    """Rank-match ciphertext letter counts (via lab1.count_letters) to corpus unigrams."""
    t0 = time.perf_counter()
    counts = _LAB1.count_letters(ciphertext)
    cipher_order = sorted(ALPHABET, key=lambda ch: (-counts.get(ch, 0), ch))
    key = [0] * KEY_LENGTH
    for c_ch, p_ch in zip(cipher_order, _CORPUS_FREQ_ORDER):
        key[ord(c_ch) - 97] = ord(p_ch) - 97
    dt = time.perf_counter() - t0
    return key, 1, dt


def solve_lab1_affine_bruteforce(ciphertext: str, model: NgramModel) -> tuple[list[int], int, float]:
    """Exhaustive search over all 12*26=312 valid affine keys (a, b)."""
    t0 = time.perf_counter()
    best_key = None
    best_score = -math.inf
    evals = 0
    for a in AFFINE_VALID_A:
        for b in range(26):
            key = _decode_affine_key(a, b)
            score = model.score(decrypt(ciphertext, key))
            evals += 1
            if score > best_score:
                best_score = score
                best_key = key
    dt = time.perf_counter() - t0
    return best_key, evals, dt


def solve_hill_climb(
    ciphertext: str,
    model: NgramModel,
    *,
    budget: int = 271_800,
    seed: int = 0,
) -> tuple[list[int], int, float]:
    """Multi-restart random-order pairwise-swap hill climbing at a fixed eval budget."""
    rng = random.Random(seed)
    t0 = time.perf_counter()
    pairs = [(i, j) for i in range(KEY_LENGTH) for j in range(i + 1, KEY_LENGTH)]
    n = model.n
    get = model._log_probs.get
    floor = model.floor

    def fast_score(key: list[int]) -> float:
        plain = "".join(ALPHABET[i] for i in key)
        table = str.maketrans(ALPHABET, plain)
        s = ciphertext.translate(table)
        return sum(get(s[i : i + n], floor) for i in range(len(s) - n + 1))

    best_overall_key = None
    best_overall_score = -math.inf
    evals = 0
    restarts = 0

    while evals < budget:
        restarts += 1
        key = random_key(rng)
        score = fast_score(key)
        evals += 1
        improved = True
        while improved and evals < budget:
            improved = False
            rng.shuffle(pairs)
            for i, j in pairs:
                if evals >= budget:
                    break
                key[i], key[j] = key[j], key[i]
                cand = fast_score(key)
                evals += 1
                if cand > score:
                    score = cand
                    improved = True
                    break
                key[i], key[j] = key[j], key[i]
        if score > best_overall_score:
            best_overall_score = score
            best_overall_key = key[:]

    dt = time.perf_counter() - t0
    return best_overall_key, evals, dt


# ---------------------------------------------------------------------------
# Configurable GA runner (reuses genetic_algorithm.build_toolbox)
# ---------------------------------------------------------------------------

def run_ga_task(task: dict) -> dict:
    """Execute one GA configuration on one instance inside a worker process."""
    _init_globals()
    n = task["n"]
    model = _MODELS[n]
    inst = task["instance"]
    pt = inst["plaintext"]
    ct = inst["ciphertext"]

    crossover = task.get("crossover", "ordered")
    toolbox_crossover = "ordered" if crossover == "none" else crossover
    cxpb = task.get("cxpb", 0.0 if crossover == "none" else 0.2)
    mutpb = task.get("mutpb", 1.0 if crossover == "none" else 0.8)
    pop_size = task.get("population_size", 300)
    generations = task.get("generations", 150)
    tries = task.get("tries", 6)
    indpb = task.get("swap_probability", 1 / KEY_LENGTH)
    tourn = task.get("tournament_size", 3)
    record_curve = task.get("record_curve", False)

    random.seed(inst["seed"])
    t0 = time.perf_counter()
    toolbox = build_toolbox(
        ct,
        model,
        crossover=toolbox_crossover,
        swap_probability=indpb,
        tournament_size=tourn,
    )

    stats = None
    if record_curve:
        stats = tools.Statistics()
        stats.register("best_ind", lambda keys: max(keys, key=lambda k: k.fitness.values))

    global_hof = tools.HallOfFame(1)
    try_accuracies = []
    try_fitnesses = []
    curves = []
    total_evals = 0

    for _ in range(tries):
        pop = toolbox.population(n=pop_size)
        try_hof = tools.HallOfFame(1)
        _, log = algorithms.eaMuPlusLambda(
            pop,
            toolbox,
            mu=pop_size,
            lambda_=pop_size,
            cxpb=cxpb,
            mutpb=mutpb,
            ngen=generations,
            stats=stats,
            halloffame=try_hof,
            verbose=False,
        )
        total_evals += pop_size + generations * pop_size
        global_hof.update(try_hof)
        k = try_hof[0]
        try_fitnesses.append(k.fitness.values[0])
        try_accuracies.append(letter_accuracy(pt, decrypt(ct, k)))
        if record_curve:
            best_inds = log.select("best_ind")
            curves.append(
                {
                    "fitness": [round(ind.fitness.values[0], 3) for ind in best_inds],
                    "accuracy": [round(letter_accuracy(pt, decrypt(ct, ind)), 4) for ind in best_inds],
                }
            )

    dt = time.perf_counter() - t0
    best_key = global_hof[0]
    best_acc = letter_accuracy(pt, decrypt(ct, best_key))
    best_fit = best_key.fitness.values[0]
    true_fit = model.score(pt)

    result = {
        "experiment": task["experiment"],
        "config": task["config"],
        "method": task.get("method", "ga"),
        "n": n,
        "length": inst["length"],
        "run_id": inst["run_id"],
        "unique_letters": inst["unique_letters"],
        "crossover": crossover,
        "cxpb": cxpb,
        "mutpb": mutpb,
        "pop_size": pop_size,
        "generations": generations,
        "tries": tries,
        "swap_prob": round(indpb, 6),
        "tournament_size": tourn,
        "accuracy": round(best_acc, 6),
        "solved_95": int(best_acc > 0.95),
        "best_fitness": round(best_fit, 4),
        "true_fitness": round(true_fit, 4),
        "fitness_gap": round(best_fit - true_fit, 4),
        "try_acc_mean": round(statistics.mean(try_accuracies), 6),
        "try_acc_std": round(statistics.stdev(try_accuracies), 6) if len(try_accuracies) > 1 else 0.0,
        "try_solved_frac": round(sum(a > 0.95 for a in try_accuracies) / len(try_accuracies), 4),
        "evals": total_evals,
        "seconds": round(dt, 3),
    }
    if record_curve:
        result["_curves"] = curves
    return result


def run_baseline_task(task: dict) -> dict:
    """Execute one baseline solver on one instance."""
    _init_globals()
    method = task["method"]
    n = task["n"]
    model = _MODELS[n]
    inst = task["instance"]
    pt = inst["plaintext"]
    ct = inst["ciphertext"]

    if method == "lab1_freq_rank":
        key, evals, dt = solve_lab1_freq_rank(ct, model)
    elif method == "lab1_affine_bf":
        key, evals, dt = solve_lab1_affine_bf_wrapper(ct, model)
    elif method == "hill_climb":
        key, evals, dt = solve_hill_climb(ct, model, budget=task["budget"], seed=inst["seed"])
    else:
        raise ValueError(f"Unknown baseline method: {method}")

    acc = letter_accuracy(pt, decrypt(ct, key))
    best_fit = model.score(decrypt(ct, key))
    true_fit = model.score(pt)
    return {
        "experiment": task["experiment"],
        "config": task["config"],
        "method": method,
        "n": n,
        "length": inst["length"],
        "run_id": inst["run_id"],
        "unique_letters": inst["unique_letters"],
        "crossover": "-",
        "cxpb": 0.0,
        "mutpb": 0.0,
        "pop_size": 0,
        "generations": 0,
        "tries": 0,
        "swap_prob": 0.0,
        "tournament_size": 0,
        "accuracy": round(acc, 6),
        "solved_95": int(acc > 0.95),
        "best_fitness": round(best_fit, 4),
        "true_fitness": round(true_fit, 4),
        "fitness_gap": round(best_fit - true_fit, 4),
        "try_acc_mean": round(acc, 6),
        "try_acc_std": 0.0,
        "try_solved_frac": float(acc > 0.95),
        "evals": evals,
        "seconds": round(dt, 4),
    }


solve_lab1_affine_bf_wrapper = solve_lab1_affine_bruteforce


def _dispatch(task: dict) -> dict:
    if task.get("kind") == "baseline":
        return run_baseline_task(task)
    return run_ga_task(task)


def run_batch(
    name: str,
    tasks: list[dict],
    workers: int,
    csv_path: Path,
    curve_path: Path | None = None,
) -> list[dict]:
    """Run ``tasks`` in parallel and save rows to ``csv_path`` (and optional curves JSON)."""
    t0 = time.perf_counter()
    print(f"\n=== {name}: {len(tasks)} tasks across {workers} workers ===", flush=True)
    ctx = mp.get_context("fork")
    results = []
    curves_out = []
    done = 0
    step = max(1, len(tasks) // 10)
    with ctx.Pool(workers) as pool:
        for res in pool.imap_unordered(_dispatch, tasks):
            if "_curves" in res:
                curves_out.append(
                    {
                        "experiment": res["experiment"],
                        "config": res["config"],
                        "n": res["n"],
                        "length": res["length"],
                        "run_id": res["run_id"],
                        "crossover": res["crossover"],
                        "true_fitness": res["true_fitness"],
                        "curves": res.pop("_curves"),
                    }
                )
            results.append(res)
            done += 1
            if done % step == 0 or done == len(tasks):
                elapsed = time.perf_counter() - t0
                print(f"  [{done:3d}/{len(tasks)}] {elapsed:6.1f}s elapsed", flush=True)

    results.sort(key=lambda r: (r["config"], r["n"], r["length"], r["run_id"]))
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(results[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    if curve_path and curves_out:
        curves_out.sort(key=lambda c: (c["config"], c["n"], c["length"], c["run_id"]))
        curve_path.write_text(json.dumps(curves_out), encoding="utf-8")

    elapsed = time.perf_counter() - t0
    print(f"  saved {csv_path} ({elapsed:.1f}s)", flush=True)
    return results


# ---------------------------------------------------------------------------
# Experiment builders
# ---------------------------------------------------------------------------

def exp_ngrams(workers: int) -> None:
    """Exp 1: n=1,2,3,4 vs lab1 & hill-climbing baselines across L=25,100,500."""
    tasks = []
    lengths = [25, 100, 500]
    n_runs = 8
    for L in lengths:
        instances = make_instances(L, n_runs)
        for inst in instances:
            # lab1 frequency-rank baseline (order-independent)
            tasks.append(
                {
                    "kind": "baseline",
                    "experiment": "ngrams",
                    "config": "lab1_freq_rank",
                    "method": "lab1_freq_rank",
                    "n": 1,
                    "instance": inst,
                }
            )
            # lab1 affine brute-force (scored with n=4)
            tasks.append(
                {
                    "kind": "baseline",
                    "experiment": "ngrams",
                    "config": "lab1_affine_bf",
                    "method": "lab1_affine_bf",
                    "n": 4,
                    "instance": inst,
                }
            )
            for n in (1, 2, 3, 4):
                # Equal-budget swap hill climbing control
                tasks.append(
                    {
                        "kind": "baseline",
                        "experiment": "ngrams",
                        "config": f"hill_climb_n{n}",
                        "method": "hill_climb",
                        "n": n,
                        "budget": 271_800,
                        "instance": inst,
                    }
                )
                # Default GA (tries=6 matches main.py default)
                tasks.append(
                    {
                        "kind": "ga",
                        "experiment": "ngrams",
                        "config": f"ga_n{n}",
                        "method": "ga",
                        "n": n,
                        "instance": inst,
                        "record_curve": (L == 500),
                    }
                )
    run_batch(
        "Exp 1: n-gram orders & baselines (L=25,100,500; tries=6, 8 runs)",
        tasks,
        workers,
        OUT_DIR / "exp1_ngrams.csv",
        OUT_DIR / "exp1_ngrams_curves.json",
    )


def exp_lengths(workers: int) -> None:
    """Exp 2: fine-grained ciphertext length sweep (extra lengths beyond 25/100/500)."""
    tasks = []
    extra_lengths = [50, 75, 150, 200, 300, 1000]
    for L in extra_lengths:
        n_runs = 6 if L == 1000 else 8
        instances = make_instances(L, n_runs)
        for inst in instances:
            tasks.append(
                {
                    "kind": "baseline",
                    "experiment": "lengths",
                    "config": "lab1_freq_rank",
                    "method": "lab1_freq_rank",
                    "n": 1,
                    "instance": inst,
                }
            )
            tasks.append(
                {
                    "kind": "baseline",
                    "experiment": "lengths",
                    "config": "lab1_affine_bf",
                    "method": "lab1_affine_bf",
                    "n": 4,
                    "instance": inst,
                }
            )
            tasks.append(
                {
                    "kind": "baseline",
                    "experiment": "lengths",
                    "config": "hill_climb_n4",
                    "method": "hill_climb",
                    "n": 4,
                    "budget": 271_800,
                    "instance": inst,
                }
            )
            for n in (3, 4):
                tasks.append(
                    {
                        "kind": "ga",
                        "experiment": "lengths",
                        "config": f"ga_n{n}",
                        "method": "ga",
                        "n": n,
                        "instance": inst,
                    }
                )
    run_batch(
        "Exp 2: ciphertext length sweep (50,75,150,200,300,1000; tries=6)",
        tasks,
        workers,
        OUT_DIR / "exp2_lengths_extra.csv",
    )


def exp_crossover(workers: int) -> None:
    """Exp 3: OX vs PMX vs mutation-only (single-try, 24 paired runs — avoids ceiling saturation)."""
    tasks = []
    configs = [
        ("ox", "ordered", 0.2, 0.8),
        ("pmx", "pmx", 0.2, 0.8),
        ("mutation_only", "none", 0.0, 1.0),
    ]
    scenarios = [(4, 500), (3, 500), (4, 100)]
    n_runs = 24
    for n, L in scenarios:
        instances = make_instances(L, n_runs)
        for label, cx, cxpb, mutpb in configs:
            for inst in instances:
                tasks.append(
                    {
                        "kind": "ga",
                        "experiment": "crossover",
                        "config": f"{label}_n{n}_L{L}",
                        "n": n,
                        "crossover": cx,
                        "cxpb": cxpb,
                        "mutpb": mutpb,
                        "tries": 1,
                        "instance": inst,
                        "record_curve": (L == 500 and n == 4),
                    }
                )
    run_batch(
        "Exp 3: crossover strategies (OX vs PMX vs mutation-only; tries=1, 24 runs)",
        tasks,
        workers,
        OUT_DIR / "exp3_crossover.csv",
        OUT_DIR / "exp3_crossover_curves.json",
    )


def exp_hparams(workers: int) -> None:
    """Exp 4: hyperparameter sweeps at L=500, n=4.

    4a/4b/4c use 20 independent single tries (tries=1) per config to measure
    per-try stall rates without hitting a 100% ceiling. 4d compares full
    ~270k-eval budget allocations across (pop_size, generations, tries).
    """
    single_instances = make_instances(500, 20)
    budget_instances = make_instances(500, 8)
    tasks = []

    # 4a: cxpb / mutpb balance for OX and PMX
    for cx in ("ordered", "pmx"):
        for cxpb in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
            mutpb = round(1.0 - cxpb, 2)
            for inst in single_instances:
                tasks.append(
                    {
                        "kind": "ga",
                        "experiment": "cxpb_sweep",
                        "config": f"{cx}_cx{cxpb:.1f}_mut{mutpb:.1f}",
                        "n": 4,
                        "crossover": cx,
                        "cxpb": cxpb,
                        "mutpb": mutpb,
                        "tries": 1,
                        "instance": inst,
                    }
                )

    # 4b: swap_probability (indpb)
    for mult in (0.5, 1.0, 2.0, 4.0, 8.0):
        indpb = mult / KEY_LENGTH
        for inst in single_instances:
            tasks.append(
                {
                    "kind": "ga",
                    "experiment": "indpb_sweep",
                    "config": f"indpb_{mult:.1f}_over_26",
                    "n": 4,
                    "swap_probability": indpb,
                    "tries": 1,
                    "instance": inst,
                }
            )

    # 4c: tournament_size
    for tsize in (2, 3, 5, 7, 10):
        for inst in single_instances:
            tasks.append(
                {
                    "kind": "ga",
                    "experiment": "tournament_sweep",
                    "config": f"tourn_{tsize}",
                    "n": 4,
                    "tournament_size": tsize,
                    "tries": 1,
                    "instance": inst,
                }
            )

    # 4d: fixed ~270k eval budget trade-off: pop_size x generations x tries
    budget_configs = [
        (100, 450, 6),
        (150, 300, 6),
        (300, 150, 6),  # default
        (600, 75, 6),
        (300, 900, 1),
        (300, 300, 3),
        (300, 75, 12),
        (300, 50, 18),
    ]
    for pop, gen, tries in budget_configs:
        for inst in budget_instances:
            tasks.append(
                {
                    "kind": "ga",
                    "experiment": "budget_alloc",
                    "config": f"pop{pop}_gen{gen}_tries{tries}",
                    "n": 4,
                    "population_size": pop,
                    "generations": gen,
                    "tries": tries,
                    "instance": inst,
                }
            )

    run_batch(
        "Exp 4: hyperparameter sweeps (cxpb, indpb, tournament, pop/gen/tries)",
        tasks,
        workers,
        OUT_DIR / "exp4_hparams.csv",
    )


def exp_affine_sanity(workers: int) -> None:
    """Exp 5: verify lab1 affine brute-force on affine-encrypted ciphertexts."""
    tasks = []
    for L in (25, 100, 500):
        instances = make_instances(L, 8, affine=True)
        for inst in instances:
            tasks.append(
                {
                    "kind": "baseline",
                    "experiment": "affine_sanity",
                    "config": "lab1_affine_bf",
                    "method": "lab1_affine_bf",
                    "n": 4,
                    "instance": inst,
                }
            )
            tasks.append(
                {
                    "kind": "baseline",
                    "experiment": "affine_sanity",
                    "config": "lab1_freq_rank",
                    "method": "lab1_freq_rank",
                    "n": 1,
                    "instance": inst,
                }
            )
            tasks.append(
                {
                    "kind": "baseline",
                    "experiment": "affine_sanity",
                    "config": "hill_climb_n4",
                    "method": "hill_climb",
                    "n": 4,
                    "budget": 271_800,
                    "instance": inst,
                }
            )
            tasks.append(
                {
                    "kind": "ga",
                    "experiment": "affine_sanity",
                    "config": "ga_n4",
                    "method": "ga",
                    "n": 4,
                    "instance": inst,
                }
            )
    run_batch(
        "Exp 5: affine-cipher sanity check (L=25,100,500; tries=6, 8 runs)",
        tasks,
        workers,
        OUT_DIR / "exp5_affine_sanity.csv",
    )


def exp_followup_tourn8(workers: int) -> None:
    """Exp 6 (follow-up): tournament_size=8 with 300x150x6 budget (replaces prior followup)."""
    tasks = []
    for L in (25, 100, 150, 200, 300, 500):
        instances = make_instances(L, 8)
        for inst in instances:
            tasks.append(
                {
                    "kind": "ga",
                    "experiment": "followup_tourn8",
                    "config": "ga_n4_t8_ox_300x150x6",
                    "method": "ga",
                    "n": 4,
                    "crossover": "ordered",
                    "cxpb": 0.2,
                    "mutpb": 0.8,
                    "population_size": 300,
                    "generations": 150,
                    "tries": 6,
                    "tournament_size": 8,
                    "instance": inst,
                    "record_curve": (L == 500),
                }
            )
            tasks.append(
                {
                    "kind": "ga",
                    "experiment": "followup_tourn8",
                    "config": "ga_n4_t8_pmx_300x150x6",
                    "method": "ga",
                    "n": 4,
                    "crossover": "pmx",
                    "cxpb": 0.2,
                    "mutpb": 0.8,
                    "population_size": 300,
                    "generations": 150,
                    "tries": 6,
                    "tournament_size": 8,
                    "instance": inst,
                    "record_curve": (L == 500),
                }
            )
    run_batch(
        "Exp 6 (follow-up): tourn=8, 300x150x6 (OX & PMX across L=25..500)",
        tasks,
        workers,
        OUT_DIR / "exp6_followup_tourn8.csv",
        OUT_DIR / "exp6_followup_tourn8_curves.json",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only",
        nargs="+",
        choices=["ngrams", "lengths", "crossover", "hparams", "affine", "followup"],
        help="Run only the named experiment(s)",
    )
    parser.add_argument("--workers", type=int, default=max(1, (mp.cpu_count() or 4) - 2))
    args = parser.parse_args()

    _init_globals()
    selected = args.only or ["ngrams", "lengths", "crossover", "hparams", "affine"]
    t_all = time.perf_counter()

    if "ngrams" in selected:
        exp_ngrams(args.workers)
    if "lengths" in selected:
        exp_lengths(args.workers)
    if "crossover" in selected:
        exp_crossover(args.workers)
    if "hparams" in selected:
        exp_hparams(args.workers)
    if "affine" in selected:
        exp_affine_sanity(args.workers)
    if "followup" in selected:
        exp_followup_tourn8(args.workers)

    print(f"\nAll selected benchmarks finished in {time.perf_counter() - t_all:.1f}s.")


if __name__ == "__main__":
    main()
