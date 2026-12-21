# Benchmark Findings

Comprehensive empirical evaluation of the genetic substitution cipher cracker (`genetic_algorithm.py`, `ngram.py`) on held-out Polish literary prose. Prepared as source data and takeaways for the project report.

All raw CSV/JSON outputs and matplotlib figures live under `data/benchmarks/` (git-ignored) and can be reproduced with `benchmark_suite.py` and `plot_benchmarks.py`. Existing project modules and the external `lab1` script were left unmodified.

---

## 1. Experimental Setup

### Corpus & N-gram Models (Author-Disjoint Split)
Downloaded from [Wolne Lektury](https://wolnelektury.pl), boilerplate-stripped, diacritics folded, and normalized to lowercase `a–z` (no spaces or punctuation):

- **Training corpus (4 books, `2,510,013` letters):** `pan-tadeusz`, `lalka-tom-pierwszy`, `lalka-tom-drugi`, `quo-vadis`
- **Held-out test corpus (2 books by different authors, `762,500` letters):** `przedwiosnie`, `chlopi-czesc-pierwsza-jesien`
- Random offsets skip the first and last `500` characters to avoid book metadata/ISBN headers.

| Order | Distinct n-grams observed | Possible (`26ⁿ`) | Alphabet coverage | Total overlapping windows | Model file |
|---|---:|---:|---:|---:|---|
| `n = 1` (unigram) | 26 | 26 | 100.0% | 2,510,013 | `data/pl_1grams.json` |
| `n = 2` (bigram) | 590 | 676 | 87.3% | 2,510,012 | `data/pl_2grams.json` |
| `n = 3` (trigram) | 8,567 | 17,576 | 48.7% | 2,510,011 | `data/pl_3grams.json` |
| `n = 4` (quadgram, default) | 76,135 | 456,976 | 16.7% | 2,510,010 | `data/pl_4grams.json` |

### Pairing, Reproducibility, and Hardware
- **Paired design:** Within each ciphertext length `L`, every solver and hyperparameter configuration ran on the exact same `(plaintext, ciphertext, run_seed)` instances (`MASTER_SEED = 42` in `benchmark_suite.py`).
- **Success criterion:** Positional letter accuracy `> 95%` (matches `DESCRIPTION.md`).
- **Runtime note:** Main suite ran `1,286` tasks across `12` forked worker processes on an AMD Ryzen 7 4800H (8 physical cores / 16 threads) in `1,501.5s`. Per-run wall-clock times reflect parallel execution under 12-worker load (single-threaded default `crack()` at `L = 500, n = 4` is ~`34s`).

### Baselines
The reference tool at `/home/bartosz/College/semester-2/advanced-cryptography/lab1/main.py` is **not** a general monoalphabetic substitution cracker: it is a 21-line helper targeting the **affine cipher** (`12 × 26 = 312` keys vs. `26! ≈ 4.03 × 10²⁶` monoalphabetic keys), containing only `count_letters`, `encode_letter`, and `decode_letter` (note: both omit the `+ 97` offset inside `chr(...)`, e.g. `encode_letter("a", 5, 8)` returns `'\x08'`), with no search loop or scoring function.

Three baselines were therefore evaluated:
1. **`lab1_freq_rank`:** Calls `lab1/main.py`'s `count_letters()` directly and rank-matches ciphertext letter counts to the training corpus unigram frequency order.
2. **`lab1_affine_bf`:** Exhaustively tests all `312` valid affine keys `(a, b)` with `gcd(a, 26) = 1` (fixing the `+ 97` offset in the harness wrapper) and picks the key maximizing the `n = 4` model score.
3. **`hill_climb` (equal-budget control group, `TODO.md` item 2):** Multi-restart first-improvement pairwise-swap hill climbing with the exact same `NgramModel.score` and evaluation budget (`271,800` evaluations).

### Default GA Settings (Baseline Config)
`population_size = 300`, `generations = 150`, `tries = 6` (`271,800` evaluations), `crossover = "ordered"` (OX), `cxpb = 0.2`, `mutpb = 0.8`, `swap_probability = 1/26`, `tournament_size = 3`, `n = 4`.

---

## 2. Main Run — N-gram Orders (`n = 1, 2, 3, 4`) vs. Baselines

*Source:* `data/benchmarks/exp1_ngrams.csv`, `data/benchmarks/exp1_ngrams_curves.json`, figure `data/benchmarks/plots/01_ngrams_and_baselines.png`. (`tries = 6`, `8` paired runs per cell.)

| Length | Method | Mean acc. | Median acc. | Std | Solved (`>95%`) | Mean per-try solve | Mean `fitness_gap` | Runs w/ `gap > 0` | Mean time |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **25** | `lab1_freq_rank` | 10.0% | 4.0% | 13.2% | 0/8 | 0.0% | +1.90 | 8/8 | `<0.001s` |
| **25** | `lab1_affine_bf` | 5.0% | 0.0% | 8.8% | 0/8 | 0.0% | −45.63 | 0/8 | `0.006s` |
| **25** | `hill_climb_n1` | 13.5% | 10.0% | 15.3% | 0/8 | 0.0% | +1.90 | 8/8 | `2.6s` |
| **25** | `hill_climb_n2` | 10.5% | 4.0% | 16.3% | 0/8 | 0.0% | +5.53 | 8/8 | `3.0s` |
| **25** | `hill_climb_n3` | 11.0% | 0.0% | 19.7% | 0/8 | 0.0% | +9.41 | 8/8 | `3.5s` |
| **25** | `hill_climb_n4` | 10.5% | 6.0% | 18.8% | 0/8 | 0.0% | +10.58 | 7/8 | `3.7s` |
| **25** | `ga_n1` | 11.0% | 0.0% | 16.9% | 0/8 | 0.0% | +1.90 | 8/8 | `10.3s` |
| **25** | `ga_n2` | 12.5% | 4.0% | 20.6% | 0/8 | 0.0% | +5.22 | 8/8 | `11.4s` |
| **25** | `ga_n3` | 14.5% | 8.0% | 14.2% | 0/8 | 0.0% | +7.32 | 7/8 | `10.7s` |
| **25** | `ga_n4` (default) | 24.0% | 16.0% | 22.2% | 0/8 | 0.0% | +8.97 | 7/8 | `11.5s` |
| **100** | `lab1_freq_rank` | 17.6% | 19.0% | 9.9% | 0/8 | 0.0% | +3.10 | 8/8 | `<0.001s` |
| **100** | `lab1_affine_bf` | 2.0% | 1.0% | 2.5% | 0/8 | 0.0% | −251.64 | 0/8 | `0.013s` |
| **100** | `hill_climb_n1` | 14.1% | 11.5% | 12.5% | 0/8 | 0.0% | +3.10 | 8/8 | `5.1s` |
| **100** | `hill_climb_n2` | 63.0% | 63.5% | 17.2% | 0/8 | 0.0% | +3.23 | 8/8 | `7.4s` |
| **100** | `hill_climb_n3` | 68.1% | 70.5% | 21.0% | 0/8 | 0.0% | −0.18 | 4/8 | `7.8s` |
| **100** | `hill_climb_n4` | **79.5%** | **92.0%** | 25.9% | **3/8** | **37.5%** | −9.71 | 2/8 | `10.2s` |
| **100** | `ga_n1` | 15.6% | 15.0% | 12.2% | 0/8 | 0.0% | +3.10 | 8/8 | `12.9s` |
| **100** | `ga_n2` | 59.6% | 67.0% | 26.3% | 0/8 | 0.0% | +1.84 | 6/8 | `15.9s` |
| **100** | `ga_n3` | 56.5% | 56.5% | 32.4% | 0/8 | 2.1% | −6.63 | 3/8 | `15.8s` |
| **100** | `ga_n4` (default) | 47.3% | 41.5% | 28.4% | 0/8 | 0.0% | −35.21 | 1/8 | `18.4s` |
| **500** | `lab1_freq_rank` | 20.8% | 23.3% | 11.1% | 0/8 | 0.0% | +3.28 | 8/8 | `<0.001s` |
| **500** | `lab1_affine_bf` | 3.8% | 3.2% | 5.1% | 0/8 | 0.0% | −1401.43 | 0/8 | `0.063s` |
| **500** | `hill_climb_n1` | 21.2% | 21.3% | 11.3% | 0/8 | 0.0% | +3.28 | 8/8 | `26.1s` |
| **500** | `hill_climb_n2` | **100.0%** | **100.0%** | 0.0% | **8/8** | **100.0%** | 0.00 | 0/8 | `34.7s` |
| **500** | `hill_climb_n3` | **100.0%** | **100.0%** | 0.0% | **8/8** | **100.0%** | 0.00 | 0/8 | `33.1s` |
| **500** | `hill_climb_n4` | **100.0%** | **100.0%** | 0.0% | **8/8** | **100.0%** | 0.00 | 0/8 | `47.7s` |
| **500** | `ga_n1` | 19.2% | 21.8% | 10.5% | 0/8 | 0.0% | +3.28 | 8/8 | `30.1s` |
| **500** | `ga_n2` | 95.0% | 100.0% | 9.5% | 6/8 | 29.2% | −6.03 | 0/8 | `39.2s` |
| **500** | `ga_n3` | **100.0%** | **100.0%** | 0.0% | **8/8** | **52.1%** | 0.00 | 0/8 | `36.9s` |
| **500** | `ga_n4` (default) | 98.9% | 100.0% | 3.0% | 7/8 | 50.0% | −17.60 | 0/8 | `49.2s` |

### Key Takeaways
1. **`n = 1` is mathematically equivalent to frequency-rank matching.** By the Rearrangement Inequality, the unigram log-probability sum is globally maximized by sorting ciphertext letter counts and pairing them with corpus unigram ranks. The GA spends `30s` converging to the same ~19–21% ceiling that `lab1_freq_rank` finds in `<0.1 ms`.
2. **Higher-order n-grams transform the landscape.** At `L = 500`, `n = 2` jumps to `95.0%` (`6/8`), while `n = 3` (`100.0%`, `8/8`) and `n = 4` (`98.9%`, `7/8`) reliably crack the cipher. `n = 3` runs ~25% faster and climbs slightly faster within 150 generations because trigrams hit the constant unseen-gram floor less often than quadgrams.
3. **Equal-budget swap hill climbing outperformed the default GA at every `L ≥ 75`.** At `L = 500`, hill climbing solved `8/8` even with `n = 2`, `n = 3`, and `n = 4`. At `L = 100`, `hill_climb_n4` reached `79.5%` (`3/8` solved, median `92.0%`) vs. `ga_n4`'s `47.3%` (`0/8`).
4. **Mean accuracy hides bimodal outcomes (why `98.9%` is *not* "one rare letter wrong").** For `ga_n4` at `L = 500`, **`7/8` runs recovered the text exactly (`100.0%`, `fitness_gap = 0.0`)**, while **`1/8` (`run_id = 5`) stalled at `91.4%`** — **43 wrong characters out of 500** with `fitness_gap = −140.83` (`−2372.14` vs. true `−2231.31`). Multiple letters were wrong due to search under-convergence, not a single rare letter. Thus `(7 × 100.0% + 91.4%) / 8 = 98.925%`. For the report, always pair the **mean** with the **median (`100.0%`)**, **solve count (`7/8`)**, and **outlier accuracy**.

---

## 3. Main Run — Model Identifiability vs. Search Failure

*Source:* `data/benchmarks/exp1_ngrams.csv`, figure `data/benchmarks/plots/02_fitness_gap_diagnostics.png`.

`fitness_gap = score(recovered) − score(true_plaintext)` separates two distinct failure modes:
- **Positive gap (`gap > 0`) with low accuracy → model/identifiability failure:** the n-gram model literally assigns a *higher* score to a wrong key than to the true plaintext.
- **Negative gap (`gap < 0`) with low accuracy → search failure:** the model *does* prefer the true plaintext, so the optimizer failed to find it.

Findings:
- **`L = 25`:** `7–8/8` runs had `gap > 0` for every n-gram order (`n = 1..4`) while accuracy stayed below `56%`. No optimizer can reliably solve `25`-char letters-only ciphertexts using only these n-gram models.
- **`L = 100`:** `n = 1` (`8/8`) and `n = 2` (`6/8`) remain underdetermined; `n = 3` (`3/8`) is borderline; `n = 4` has `gap > 0` in only `1/8` runs (mean gap `−35.21`), meaning `ga_n4`'s `47.3%` is predominantly a **search failure** (confirmed by `hill_climb_n4` hitting `79.5%` on the same landscape).
- **`L = 500`:** `0/8` runs have `gap > 0` for `n = 2, 3, 4` — every remaining error is pure search under-convergence.

---

## 4. Main Run — Ciphertext Length Sweep (`L = 25..1000`)

*Source:* `data/benchmarks/exp1_ngrams.csv` + `data/benchmarks/exp2_lengths_extra.csv`, figure `data/benchmarks/plots/03_length_sweep.png`. (`tries = 6`; `n = 8` runs for `L ≤ 500`, `n = 6` for `L = 1000`.)

| `L` | Avg. unique letters | `ga_n4` (default) | `ga_n3` | `hill_climb_n4` | `lab1_freq_rank` | `lab1_affine_bf` |
|---:|---:|---:|---:|---:|---:|---:|
| 25 | 13.25 | 24.0% (0/8) | 14.5% (0/8) | 10.5% (0/8) | 10.0% (0/8) | 5.0% (0/8) |
| 50 | 19.25 | 38.3% (0/8) | 28.0% (0/8) | 36.8% (0/8) | 15.0% (0/8) | 14.0% (0/8) |
| 75 | 20.00 | 20.3% (0/8) | 28.3% (0/8) | 78.0% (1/8) | 12.2% (0/8) | 9.5% (0/8) |
| 100 | 20.75 | 47.3% (0/8) | 56.5% (0/8) | 79.5% (3/8) | 17.6% (0/8) | 2.0% (0/8) |
| 150 | 21.25 | 65.3% (2/8) | 72.5% (0/8) | **99.8% (8/8)** | 24.7% (0/8) | 5.0% (0/8) |
| 200 | 22.00 | **98.1% (7/8)** | 79.4% (4/8) | **100.0% (8/8)** | 14.4% (0/8) | 3.2% (0/8) |
| 300 | 22.50 | **98.7% (6/8)** | **98.4% (7/8)** | **100.0% (8/8)** | 18.0% (0/8) | 2.3% (0/8) |
| 500 | 22.50 | 98.9% (7/8) | **100.0% (8/8)** | **100.0% (8/8)** | 20.8% (0/8) | 3.8% (0/8) |
| 1000 | 23.00 | **100.0% (6/6)** | **100.0% (6/6)** | **100.0% (6/6)** | 20.9% (0/6) | 3.8% (0/6) |

### Are `25 / 100 / 500` Characters Sensible?
- **`25` chars (short):** Not useful for differentiating solvers — only `~13.3/26` letters appear and the model is underdetermined. Keep only as a documented lower-bound sanity check.
- **`100` chars (medium):** Very sensible — sits squarely in the transition zone (`~20.8/26` letters) and strongly differentiates algorithms and n-gram orders.
- **`500` chars (long):** Sensible as the project's pass/fail regression criterion (`>95%`), but saturated (`99–100%`) for hyperparameter tuning.
- **Recommended cutoff trio for future comparisons:** **`75 / 150 / 500`** or **`100 / 200 / 500`**.
  - Practical `>95%` threshold: **`~150` chars** (`hill_climb_n4`), **`~200` chars** (`ga_n4`), **`~300` chars** (`ga_n3`).

---

## 5. Main Run — Crossover Strategies (OX vs. PMX vs. Mutation-Only)

*Source:* `data/benchmarks/exp3_crossover.csv`, `data/benchmarks/exp3_crossover_curves.json`, figure `data/benchmarks/plots/04_crossover_comparison.png`. Run with **`tries = 1`** (`24` paired runs) to avoid 6-try ceiling saturation.

| Scenario | Operator | Mean acc. | Median acc. | Std | Single-try solved (`>95%`) | Mean time |
|---|---|---:|---:|---:|---:|---:|
| `n = 4, L = 500` | OX (`ordered`, `cx = 0.2`) | **87.8%** | 99.7% | 23.1% | 16/24 (66.7%) | `8.80s` |
| `n = 4, L = 500` | PMX (`cx = 0.2`) | 78.3% | **100.0%** | 38.6% | **18/24 (75.0%)** | `8.04s` |
| `n = 4, L = 500` | Mutation-only (`cx = 0.0`) | 73.3% | 94.7% | 36.6% | 12/24 (50.0%) | `8.03s` |
| `n = 3, L = 500` | OX (`ordered`, `cx = 0.2`) | **87.1%** | 99.0% | 25.5% | **17/24 (70.8%)** | `7.70s` |
| `n = 3, L = 500` | PMX (`cx = 0.2`) | 80.6% | **100.0%** | 34.6% | **17/24 (70.8%)** | `6.83s` |
| `n = 3, L = 500` | Mutation-only (`cx = 0.0`) | 78.3% | 90.6% | 29.4% | 9/24 (37.5%) | `6.99s` |
| `n = 4, L = 100` | OX (`ordered`, `cx = 0.2`) | 24.9% | 14.0% | 26.4% | 1/24 (4.2%) | `2.74s` |
| `n = 4, L = 100` | PMX (`cx = 0.2`) | **31.6%** | **22.5%** | 29.8% | 1/24 (4.2%) | `2.72s` |
| `n = 4, L = 100` | Mutation-only (`cx = 0.0`) | 30.4% | 20.5% | 31.1% | **2/24 (8.3%)** | `2.40s` |

Paired OX vs. PMX accuracy wins/ties/losses:
- `n = 4, L = 500`: `6 / 9 / 9`
- `n = 3, L = 500`: `7 / 8 / 9`
- `n = 4, L = 100`: `7 / 1 / 16`

Key takeaways:
- **Crossover genuinely helps at `L = 500`**: lifts single-try solve rate from `50%` → `67–75%` (`n = 4`) and from `38%` → `71%` (`n = 3`).
- **PMX vs. OX is a speed/bimodality trade-off**: PMX preserves absolute positions (matching the ciphertext→plaintext key encoding), giving faster initial convergence and more exact `100%` solves (`18/24` vs. `16/24`), but crashes severely (`1–32%`) when it stalls. OX climbs more smoothly, has lower variance, and was still ascending steeply at generation `150`.

---

## 6. Main Run — Hyperparameter Sweeps (`L = 500, n = 4`)

*Source:* `data/benchmarks/exp4_hparams.csv`, figure `data/benchmarks/plots/05_hyperparameter_sweeps.png`.

Sweeps 6a–6c use `tries = 1` (`20` paired runs per setting) so per-try solve rate `p` is measurable without hitting a `100%` ceiling. `proj_6try = 1 − (1 − p)⁶`.

### 6a. Crossover vs. Mutation Balance (`cxpb`, `mutpb = 1 − cxpb`)

| Operator | `cxpb / mutpb` | Mean acc. | Median acc. | Std | Single-try solved | `proj_6try` |
|---|---:|---:|---:|---:|---:|---:|
| OX | `0.0 / 1.0` | 77.5% | 95.6% | 33.9% | 11/20 (55%) | 99.2% |
| OX | **`0.2 / 0.8` (default)** | **85.8%** | **99.7%** | 24.9% | **12/20 (60%)** | **99.6%** |
| OX | `0.4 / 0.6` | 64.2% | 87.2% | 38.9% | 8/20 (40%) | 95.3% |
| OX | `0.6 / 0.4` | 69.6% | 80.8% | 31.8% | 7/20 (35%) | 92.5% |
| OX | `0.8 / 0.2` | 43.6% | 37.6% | 37.9% | 3/20 (15%) | 62.3% |
| OX | `1.0 / 0.0` | 15.6% | 13.1% | 13.9% | 0/20 (0%) | 0.0% |
| PMX | `0.0 / 1.0` | 77.5% | 95.6% | 33.9% | 11/20 (55%) | 99.2% |
| PMX | **`0.2 / 0.8`** | **78.6%** | **100.0%** | 38.5% | **15/20 (75%)** | **100.0%** |
| PMX | `0.4 / 0.6` | 73.3% | 100.0% | 37.2% | 12/20 (60%) | 99.6% |
| PMX | `0.6 / 0.4` | 65.9% | 84.9% | 38.6% | 10/20 (50%) | 98.4% |
| PMX | `0.8 / 0.2` | 66.9% | 90.5% | 39.7% | 8/20 (40%) | 95.3% |
| PMX | `1.0 / 0.0` | 47.7% | 53.0% | 31.4% | 0/20 (0%) | 0.0% |

Both OX and PMX peak cleanly at **`cxpb = 0.2, mutpb = 0.8`**, and both collapse to `0/20` solved with zero mutation.

### 6b. Swap Mutation Probability (`indpb`)

| `indpb` | Mean acc. | Median acc. | Std | Single-try solved | `proj_6try` |
|---:|---:|---:|---:|---:|---:|
| `0.5/26` | 68.2% | 91.6% | 39.3% | 10/20 (50%) | 98.4% |
| **`1/26` (default)** | **85.8%** | **99.7%** | 24.9% | **12/20 (60%)** | **99.6%** |
| `2/26` | 69.6% | 87.5% | 34.7% | 6/20 (30%) | 88.2% |
| `4/26` | 50.7% | 59.0% | 30.1% | 0/20 (0%) | 0.0% |
| `8/26` | 30.8% | 25.2% | 19.8% | 0/20 (0%) | 0.0% |

The default **`1/26`** (~1 expected swap per mutated individual) sits at a sharp optimum; larger values destroy partial solutions.

### 6c. Tournament Size (Selection Pressure)

| `tournament_size` | Mean acc. | Median acc. | Std | Single-try solved | `proj_6try` |
|---:|---:|---:|---:|---:|---:|
| `2` | 54.7% | 73.5% | 33.3% | 0/20 (0%) | 0.0% |
| `3` (default) | 85.8% | 99.7% | 24.9% | 12/20 (60%) | 99.6% |
| `5` | 77.7% | 100.0% | 38.2% | 14/20 (70%) | 99.9% |
| `7` | 86.6% | 100.0% | 32.5% | 17/20 (85%) | 100.0% |
| **`10`** | **93.4%** | **100.0%** | 21.8% | **18/20 (90%)** | **100.0%** |

**Important contradiction with `DESCRIPTION.md`:** `DESCRIPTION.md` hypothesized that strong tournament pressure would cause premature convergence around 30%. Empirically, because `eaMuPlusLambda` + `varOr` selects parents *uniformly at random*, fitness acts **only** during survivor selection — so `tournsize = 3` is too weak, and single-try solve rate rose monotonically from `0%` (`t = 2`) to **`90%`** (`t = 10`).

### 6d. Fixed `~270k`-Evaluation Budget Allocation (`pop × gen × tries`, `8` paired runs)

| Config (`pop × gen × tries`) | Evals | Mean acc. | Std | Solved (`>95%`) | Mean per-try solve | Mean time |
|---|---:|---:|---:|---:|---:|---:|
| `100 × 450 × 6` | 270,600 | **100.0%** | 0.0% | **8/8** | 66.7% | `48.3s` |
| `150 × 300 × 6` | 270,900 | **100.0%** | 0.0% | **8/8** | 72.9% | `50.2s` |
| `300 × 150 × 6` (default) | 271,800 | 98.9% | 3.0% | 7/8 | 50.0% | `57.3s` |
| `600 × 75 × 6` | 273,600 | 86.2% | 6.8% | 1/8 | 2.1% | `48.3s` |
| **`300 × 900 × 1`** | 270,300 | **100.0%** | 0.0% | **8/8** | **100.0%** | `56.4s` |
| **`300 × 300 × 3`** | 270,900 | **100.0%** | 0.0% | **8/8** | **87.5%** | `47.2s` |
| `300 × 75 × 12` | 273,600 | 86.2% | 6.7% | 0/8 | 1.0% | `56.2s` |
| `300 × 50 × 18` | 275,400 | 72.7% | 11.7% | 0/8 | 0.0% | `41.9s` |

**Important contradiction with `DESCRIPTION.md`:** `150` generations was **under-converged** (both `n = 3` and `n = 4` curves are still climbing sharply at gen 150 in `01_ngrams_and_baselines.png` Panel B and `04_crossover_comparison.png` Panel C). Allocating the same budget to fewer, longer runs (`300 × 300 × 3` or `300 × 900 × 1`) or smaller populations with more generations (`150 × 300 × 6`, `100 × 450 × 6`) achieved **8/8 (100.0%)**, while shorter runs (`50` or `75` generations) failed completely.

---

## 7. Main Run — Affine vs. Monoalphabetic Baseline Check (`lab1`)

*Source:* `data/benchmarks/exp5_affine_sanity.csv` vs. `data/benchmarks/exp1_ngrams.csv`, figure `data/benchmarks/plots/06_affine_vs_monoalphabetic.png`. (`8` paired runs per cell.)

| Cipher type | `L` | `lab1_affine_bf` | `lab1_freq_rank` | `hill_climb_n4` | `ga_n4` (default) |
|---|---:|---:|---:|---:|---:|
| Affine (`312` keys) | 25 | **100.0% (8/8)** in `0.007s` | 16.0% (0/8) | 20.5% (0/8) | 19.5% (0/8) |
| Affine (`312` keys) | 100 | **100.0% (8/8)** in `0.013s` | 16.3% (0/8) | 86.1% (2/8) | 61.1% (1/8) |
| Affine (`312` keys) | 500 | **100.0% (8/8)** in `0.052s` | 21.2% (0/8) | 99.98% (8/8) | 99.98% (8/8) |
| Monoalphabetic (`26!`) | 25 | 5.0% (0/8) | 10.0% (0/8) | 10.5% (0/8) | 24.0% (0/8) |
| Monoalphabetic (`26!`) | 100 | 2.0% (0/8) | 17.6% (0/8) | 79.5% (3/8) | 47.3% (0/8) |
| Monoalphabetic (`26!`) | 500 | 3.8% (0/8) | 20.8% (0/8) | **100.0% (8/8)** | 98.9% (7/8) |

This verifies that the wrapped `lab1` affine brute-force works perfectly inside its own threat model (even at `25` chars), yet drops to random-key chance (`~2–5%`) on arbitrary monoalphabetic permutations — motivating evolutionary or local-search attacks.

---

## 8. Additional Research (Conducted After Main Benchmark Run)

> **Note:** The experiment below was run **after** the main benchmark (`exp1`–`exp5`) completed, saved strictly to separate files (`exp6_followup_tourn8.csv`, `exp6_followup_tourn8_curves.json`, `plots/07_followup_tourn8.png`) without overwriting any main-run results. (Replaces an earlier battery-throttled `tourn=10, 300×300×3` draft run.)

### Motivation
Main-run sweep **6c** showed strong gains from raising `tournament_size` above the default `3` (`t = 7` hit `85%` and `t = 10` hit `90%` single-try solve rate at `L = 500`). This follow-up tests raising selection pressure cleanly to **`tournament_size = 8`** while keeping the **exact default budget and restart count (`300 × 150 × 6`, `271,800` evals)** — evaluating both **OX** and **PMX** across all 6 lengths `L = 25, 100, 150, 200, 300, 500` on the **exact same `8` paired instances** from `exp1`–`exp2` (`96` rows total: `72` in the initial `179.9s` run + `24` missing PMX rows at `L = 25, 200, 300` added in `51.6s`, 12 workers, AC power).

*Source:* `data/benchmarks/exp6_followup_tourn8.csv`, `data/benchmarks/exp6_followup_tourn8_curves.json`, figure `data/benchmarks/plots/07_followup_tourn8.png`.

### Results vs. Main-Run Default GA and Hill Climbing (`n = 4`)

| `L` | Default GA (`t=3, OX, 300×150×6`) | Follow-up OX (`t=8, 300×150×6`) | Follow-up PMX (`t=8, 300×150×6`) | Hill climb (`n=4`) | Paired W/T/L (`t=8 OX` vs. def.) |
|---:|---:|---:|---:|---:|---:|
| 25 | 24.0% (0/8, try 0.0%) | 7.5% (0/8, try 0.0%) | 15.0% (0/8, try 0.0%) | 10.5% (0/8) | 2 / 0 / 6 |
| 100 | 47.2% (0/8, try 0.0%) | 41.0% (0/8, try 0.0%) | **58.4% (1/8, try 4.2%)** | **79.5% (3/8)** | 3 / 0 / 5 |
| 150 | 65.2% (2/8, try 8.3%) | **90.7% (7/8, try 18.8%)** | 69.6% (4/8, try 12.5%) | **99.8% (8/8)** | **6 / 0 / 2** |
| 200 | **98.1% (7/8, try 22.9%)** | 93.5% (5/8, try 16.7%) | 91.2% (7/8, try 22.9%) | **100.0% (8/8)** | 1 / 5 / 2 |
| 300 | 98.7% (6/8, try 20.8%) | **100.0% (8/8, try 45.8%)** | 90.1% (7/8, try 41.7%) | **100.0% (8/8)** | **2 / 6 / 0** |
| 500 | 98.9% (7/8, try 50.0%) | **100.0% (8/8, try 70.8%)** | **100.0% (8/8, try 64.6%)** | **100.0% (8/8)** | **1 / 7 / 0** |

Additional follow-up metrics (`exp6_followup_tourn8.csv`):

| `L` | Config | Median acc. | Std | Mean `fitness_gap` | Runs w/ `gap > 0` | Mean time |
|---:|---|---:|---:|---:|---:|---:|
| 25 | `t=8, OX, 300×150×6` | 6.0% | 7.5% | +7.45 | 6/8 | `12.9s` |
| 25 | `t=8, PMX, 300×150×6` | 14.0% | 11.3% | +6.91 | 6/8 | `10.6s` |
| 100 | `t=8, OX, 300×150×6` | 38.0% | 26.2% | −34.72 | 1/8 | `20.6s` |
| 100 | `t=8, PMX, 300×150×6` | 53.0% | 29.3% | −23.29 | 1/8 | `19.0s` |
| 150 | `t=8, OX, 300×150×6` | 100.0% | 23.8% | −14.82 | 1/8 | `23.0s` |
| 150 | `t=8, PMX, 300×150×6` | 95.0% | 40.0% | −40.02 | 0/8 | `21.7s` |
| 200 | `t=8, OX, 300×150×6` | 100.0% | 9.5% | −18.55 | 0/8 | `26.8s` |
| 200 | `t=8, PMX, 300×150×6` | 100.0% | 24.9% | −15.97 | 0/8 | `23.0s` |
| 300 | `t=8, OX, 300×150×6` | 100.0% | 0.0% | 0.00 | 0/8 | `34.3s` |
| 300 | `t=8, PMX, 300×150×6` | 100.0% | 28.1% | −31.47 | 0/8 | `25.1s` |
| 500 | `t=8, OX, 300×150×6` | 100.0% | 0.0% | 0.00 | 0/8 | `48.4s` |
| 500 | `t=8, PMX, 300×150×6` | 100.0% | 0.0% | 0.00 | 0/8 | `48.5s` |

### Key Additional Insights
1. **Raising `tournament_size` from `3` → `8` while keeping `6` restarts is a clear overall upgrade.**
   - **`L = 150`:** jumped from `65.2% (2/8)` → **`90.7% (7/8, median 100.0%)`**, winning `6/8` paired runs (`+25.5` pp!).
   - **`L = 300`:** OX jumped from `98.7% (6/8)` → **`100.0% (8/8)`**, more than doubling per-try solve rate (`20.8%` → **`45.8%`**).
   - **`L = 500`:** both OX and PMX solved **`8/8 (100.0%)`** with per-try solve rates of **`70.8%` (OX)** and **`64.6%` (PMX)** vs. default `50.0%`, at essentially identical runtime (`48.4s` vs. `49.2s`).
2. **Keeping `6` restarts protected medium lengths (`L = 150–300`).** Unlike strong selection with fewer restarts, keeping `300 × 150 × 6` preserved high solve counts across the transition zone (`L = 150`: OX `7/8`; `L = 200`: PMX `7/8`, OX `5/8`; `L = 300`: OX `8/8`, PMX `7/8`). At `L = 100`, **PMX (`58.4%`, `1/8`)** outperformed OX (`41.0%`, `0/8`).
3. **PMX's bimodality shows up again at `L = 200` and `L = 300`.** In both cases, **`7/8` PMX runs solved `100.0%` exactly** while the single outlier **`run_id = 5`** stalled badly (`29.5%`, `gap = −127.75` at `L = 200`; `20.7%`, `gap = −251.79` at `L = 300`), pulling means down to `91.2%` and `90.1%` despite `100.0%` medians — the same reason mean accuracy alone can be misleading (see Section 2, takeaway 4).
4. **Practical >95% threshold shifts down toward `~150–200` chars**, bringing the GA much closer to swap hill climbing (`99.8%` at `150`, `100%` at `200–500`), though hill climbing still leads cleanly at `L = 100–200`.

---

## 9. Summary of Artifacts & Reproduction

| File | Description |
|---|---|
| `benchmark_suite.py` | Paired multi-process benchmark harness (reuses project modules and `lab1/main.py` read-only) |
| `plot_benchmarks.py` | Generates all matplotlib PNGs from `data/benchmarks/*.csv` and `*.json` |
| `data/benchmarks/exp1_ngrams.csv` (+ `_curves.json`) | Main run Exp 1: `n = 1..4` vs. baselines at `L = 25, 100, 500` |
| `data/benchmarks/exp2_lengths_extra.csv` | Main run Exp 2: extra lengths `50, 75, 150, 200, 300, 1000` |
| `data/benchmarks/exp3_crossover.csv` (+ `_curves.json`) | Main run Exp 3: OX vs. PMX vs. mutation-only (`tries = 1`, `24` runs) |
| `data/benchmarks/exp4_hparams.csv` | Main run Exp 4: `cxpb`, `indpb`, `tournament_size`, `pop × gen × tries` |
| `data/benchmarks/exp5_affine_sanity.csv` | Main run Exp 5: affine-encrypted ciphertexts vs. `lab1` |
| `data/benchmarks/exp6_followup_tourn8.csv` (+ `_curves.json`) | **Post-run follow-up:** `tourn = 8`, `300 × 150 × 6` (OX & PMX across `L = 25..500`, `96` rows) |
| `data/benchmarks/plots/01_*.png` – `06_*.png` | Main run figures |
| `data/benchmarks/plots/07_followup_tourn8.png` | **Post-run follow-up** figure |

```bash
python3 benchmark_suite.py --workers 12                 # main run (exp1-exp5)
python3 benchmark_suite.py --only followup --workers 12 # post-run follow-up (exp6)
python3 plot_benchmarks.py                              # regenerate plots
```
