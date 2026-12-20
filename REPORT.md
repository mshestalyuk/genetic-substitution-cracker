# Report Implementation Plan (`.tex`)

Blueprint for writing the final LaTeX (`.tex`) report on **Automated Cryptanalysis of Substitution Ciphers Using Genetic Algorithms**. Maps every section directly to verified code, data files, figures, and empirical numbers already present in this repository.

---

## 0. Master Inventory of Source Files

Use these files as the single source of truth while drafting the `.tex` document (do not invent numbers outside them):

### Documentation & Brief
| File | What it contains |
|---|---|
| `DESCRIPTION.md` | Project brief (Project 5, threat model, >95% at 500 chars criterion, Wolne Lektury / Gutenberg dataset link, literature refs) + full technical documentation (alphabet folding, n-gram log-scoring, key representation, DEAP operators, `(μ + λ)` loop, limitations, glossary). Note: check `git diff DESCRIPTION.md` before quoting verbatim; empirical results in `FINDINGS.md` supersede its original claims on `tournament_size` and `generations`. |
| `FINDINGS.md` | Complete verified benchmark results, tables, diagnostics, post-run `tourn = 8` follow-up (Section 8), and reproduction commands (Section 9). |
| `README.md` | Quickstart commands, Wolne Lektury book slugs, Docker usage. |
| `TODO.md` | Original next-steps list (tuning, control group, plots, report). |

### Source Code (Implementation & Harness)
| File | Role |
|---|---|
| `corpus.py` | Downloads books (`fetch`), strips Gutenberg / Wolne Lektury boilerplate (`strip_boilerplate`), folds diacritics incl. `ł→l` (`fold_diacritics`), normalizes to lowercase `a–z` (`normalize`). |
| `cipher.py` | Strategy-pattern `SubstitutionCipher("caesar" \| "monoalphabetic")`, stdlib only. |
| `ngram.py` | Overlapping character `NgramModel`, MLE counts, `log10` probability sum (`score`), constant floor `log10(0.01 / total)`, JSON save/load. |
| `genetic_algorithm.py` | DEAP permutation individuals (`KeyIndividual`), `build_toolbox` (OX `cxOrdered` / PMX `cxPartialyMatched`, `mutShuffleIndexes`, `selTournament`), `crack()` (`eaMuPlusLambda` + `HallOfFame(1)` + restarts). |
| `main.py` | CLI subcommands: `encrypt`, `crack`, `benchmark` (`letter_accuracy`, CSV export, `-v`/`-vv`). |
| `benchmark_suite.py` | Paired multi-process benchmark harness (12 forked workers, `MASTER_SEED = 42`), baselines (`lab1_freq_rank`, `lab1_affine_bf`, equal-budget `hill_climb`), `exp1`–`exp6`. |
| `plot_benchmarks.py` | Generates all 7 matplotlib figures from `data/benchmarks/`. |
| `/home/bartosz/College/semester-2/advanced-cryptography/lab1/main.py` | External Lab 1 reference helper (`count_letters`, affine `encode_letter`/`decode_letter` missing `+ 97` offset) imported read-only as baseline. |
| `tests/` | 29 unit tests (`test_cipher.py`, `test_corpus.py`, `test_ngram.py`, `test_genetic_algorithm.py`) + offline `sample_text.py`. |

### Empirical Data & Figures (git-ignored under `data/benchmarks/`)
| File | Contents |
|---|---|
| `data/pl_{1,2,3,4}grams.json` | Trained Polish n-gram models (`2,510,013` train letters; `26` / `590` / `8,567` / `76,135` distinct grams). |
| `data/benchmarks/exp1_ngrams.csv` (+ `_curves.json`) | Main run Exp 1: `n = 1..4` GA vs. `hill_climb` & `lab1` baselines at `L = 25, 100, 500` (`tries = 6`, 8 paired runs) + per-gen curves at `L = 500`. |
| `data/benchmarks/exp2_lengths_extra.csv` | Main run Exp 2: extra lengths `50, 75, 150, 200, 300, 1000`. |
| `data/benchmarks/exp3_crossover.csv` (+ `_curves.json`) | Main run Exp 3: OX vs. PMX vs. mutation-only (`tries = 1`, 24 paired runs) + convergence curves. |
| `data/benchmarks/exp4_hparams.csv` | Main run Exp 4: `cxpb/mutpb` (OX & PMX), `swap_probability`, `tournament_size`, fixed-budget `pop × gen × tries`. |
| `data/benchmarks/exp5_affine_sanity.csv` | Main run Exp 5: affine-encrypted ciphertexts vs. `lab1` (`L = 25, 100, 500`). |
| `data/benchmarks/exp6_followup_tourn8.csv` (+ `_curves.json`) | **Post-run follow-up Exp 6:** `tourn = 8`, `300×150×6`, OX & PMX across all 6 lengths (`L = 25..500`, 96 rows) + `L = 500` curves. |
| `data/benchmarks/plots/01_ngrams_and_baselines.png` | Fig: `n = 1..4` vs. baselines at `L = 25/100/500` + per-try accuracy & fitness curves. |
| `data/benchmarks/plots/02_fitness_gap_diagnostics.png` | Fig: `best_fitness − true_fitness` vs. accuracy (identifiability vs. search failure). |
| `data/benchmarks/plots/03_length_sweep.png` | Fig: accuracy, `>95%` solve rate (Wilson 95% CI), and alphabet coverage across `L = 25..1000`. |
| `data/benchmarks/plots/04_crossover_comparison.png` | Fig: OX vs. PMX vs. mutation-only (solve rate, boxplots, convergence speed). |
| `data/benchmarks/plots/05_hyperparameter_sweeps.png` | Fig: `cxpb`, `indpb`, `tournament_size`, fixed-budget `pop × gen × tries`. |
| `data/benchmarks/plots/06_affine_vs_monoalphabetic.png` | Fig: `lab1` affine BF & freq-rank vs. HC & GA on affine vs. monoalphabetic ciphertexts. |
| `data/benchmarks/plots/07_followup_tourn8.png` | Fig: **Post-run follow-up** `tourn = 8, 300×150×6` (OX & PMX) vs. default GA and hill climbing. |

---

## 1. LaTeX Setup & Document Structure

- **Document class:** `\documentclass[11pt,a4paper]{article}` (or `IEEEtran` if required by the course — `article` with `geometry` fits a title page cleanly).
- **Recommended packages:** `geometry`, `graphicx`, `booktabs`, `array`, `amsmath`, `amssymb`, `float`, `subcaption`, `hyperref`, `xcolor`, `listings` (or `minted`), and `fontspec` (if XeLaTeX/LuaLaTeX for Polish diacritics like `ą, ć, ł, ż`) or `\usepackage[utf8]{inputenc}` + `\usepackage[T1]{fontenc}`.
- **Graphics path:** Copy `data/benchmarks/plots/*.png` into `report/figures/` (or set `\graphicspath{{data/benchmarks/plots/}}`) so the `.tex` stays self-contained when submitted.
- **Formatting conventions:**
  - Use `booktabs` (`\toprule`, `\midrule`, `\bottomrule`) for all tables.
  - Cite literature with BibTeX (`\cite{...}`) using the references from `DESCRIPTION.md` §15: Picek et al. (2016), Fortin et al. / DEAP (2012), Goldberg (1989), Goldberg & Lingle (1985), Wolne Lektury, Project Gutenberg (2024).
  - Keep every benchmark claim tied to its exact CSV and figure label.

---

## 2. Title Page Plan

Use `\begin{titlepage}` with clean vertical spacing (`\vfill`), no page number (`\thispagestyle{empty}`):

1. **University logo placeholder:** Centered framed box or `\fbox{\parbox[c][2.5cm][c]{5cm}{\centering [University Logo]}}` (or `\includegraphics[width=4.5cm]{logo.png}` commented out ready to drop in).
2. **University / Faculty / Department** placeholder line underneath logo.
3. **Subject name:** e.g., *Advanced Cryptography and Cryptanalysis* (or exact Polish/English course name).
4. **Report title:** *Automated Cryptanalysis of Monoalphabetic Substitution Ciphers Using Genetic Algorithms*.
5. **Optional subtitle:** *Implementation, N-gram Fitness Evaluation, and Empirical Benchmarks on Polish Literary Texts*.
6. **Authors:** From git history (verify exact display names & add student IDs):
   - Bartosz Sajecki
   - Paweł Piechnik
   - Maks `[surname TBD]`
7. **Date:** December 20, 2026 (or submission date).

---

## 3. Section-by-Section Implementation Plan

### Section 1: Hardware and Software Environment
*Goal:* Make all timing and reproducibility claims concrete and auditable. (~0.3–0.5 page)

- **Content:** Brief table listing exact host hardware and Python environment used for all benchmarks (`benchmark_suite.py` ran across `12` forked worker processes; note single-threaded `crack()` timing vs. 12-worker parallel load).
- **Verified values to put in `\label{tab:environment}`:**
  - **OS / Kernel:** Manjaro Linux (`Linux 6.12.77-1-MANJARO`, `x86_64`)
  - **CPU:** AMD Ryzen 7 4800H with Radeon Graphics — 8 physical cores / 16 threads (base/scaled 1.4–2.9 GHz noted by `lscpu`)
  - **RAM:** 15 GiB
  - **GPU:** NVIDIA GeForce GTX 1650 Ti Mobile (TU117M) *(explicitly note: **unused** — entire attack and benchmark suite are CPU-only Python)*
  - **Power state note:** Main run (`exp1`–`exp5`, `1,501.5s`) ran across 12 workers; post-run follow-up (`exp6`, `179.9s` + `51.6s`) was re-run on AC power after an initial battery-throttled draft.
  - **Python:** `3.14.3`
  - **Key libraries:** `deap 1.4.4`, `numpy 2.4.3`, `pandas 3.1.1`, `matplotlib 3.10.8`, `scipy 1.17.1`
  - **Reproducibility:** Fixed `MASTER_SEED = 42` in `benchmark_suite.py`; `random.seed(...)` seeds excerpt selection, cipher keys, and DEAP operators.

---

### Section 2: Introduction
*Goal:* Frame the cryptanalytic problem, threat model, baseline ciphers, and proposed method. (~1 page)

- **2.1 Classical substitution ciphers being cracked:**
  - **Monoalphabetic substitution cipher:** arbitrary bijection on the 26-letter alphabet (`a–z`); key space `26! ≈ 4.03 × 10²⁶` (brute force infeasible). Reference `cipher.py`.
  - **Affine cipher (contrast / `lab1` context):** linear subset `e(x) = (ax + b) mod 26` with `gcd(a, 26) = 1` (12 valid `a` values, Caesar when `a = 1`); key space only `12 × 26 = 312` keys (trivial brute force). Include concise comparison table (`Key formula`, `Key space`, `Brute-forceable?`, `Subset relation`).
- **2.2 Threat model & evaluation criterion:**
  - **Ciphertext-Only Attack (COA):** letters only (`a–z`), spaces and punctuation removed before encryption so word boundaries are never leaked; attacker knows only ciphertext, cipher family, and a reference corpus in the same language.
  - **Evaluation metric:** Positional **letter accuracy** on recovered plaintext (not key equality, because unused letters produce indistinguishable equivalent keys — e.g., ~`3.5` missing letters at `L = 500` gives `≈24` equivalent keys). Target: **`> 95%` accuracy on `500`-character ciphertexts** (`DESCRIPTION.md`).
- **2.3 Method overview & baselines:**
  - Primary method: **Genetic Algorithm (GA)** implemented in DEAP guided by a character **n-gram language model**.
  - Baselines compared against:
    1. External `lab1` helper (`count_letters` frequency-rank matching + 312-key affine brute-force wrapper fixing missing `+ 97` offset).
    2. Multi-restart pairwise-swap **hill climbing** (`TODO.md` item 2) at the exact same evaluation budget (`271,800` evals).
  - Briefly preview report structure.

---

### Section 3: Genetic Algorithms
*Goal:* Explain *why* a GA fits this problem, its exact representation and operators, and the full evolutionary loop. (~1.5–2 pages)

- **3.1 Problem characteristics & why a GA is used:**
  - Black-box combinatorial optimization over the symmetric group `S_26` (`26!` permutations): no gradient, discrete constrained space, flat floor-dominated landscape far from the optimum, steep ridge near the optimum, multiple local optima where single swaps stall.
  - Why GA over alternatives (and contrast with hill climbing): maintains a population of partial solutions, explores multiple basins in parallel, recombines partial keys via crossover, and uses permutation-safe operators so every offspring is automatically valid without repair.
  - Brief comparison table: **Swap Hill Climbing vs. Genetic Algorithm** (active state, move operators, information sharing, acceptance rule, local-optima strategy).
- **3.2 Key representation (encoding):**
  - Individual = list of 26 integers forming a permutation of `0..25` in the **decryption** direction: `individual[j] = i` means ciphertext `ALPHABET[j] → plaintext ALPHABET[i]`.
  - Explain why decryption direction avoids inverting keys during every fitness evaluation, and note equivalent keys from absent letters (`~22.5/26` unique letters at `L = 500`).
- **3.3 Fitness function (n-gram language model):**
  - Formula: overlapping windows (`L − n + 1` grams), MLE `P(g) = count(g) / total`, fitness `F(k) = Σ log₁₀ P(g)` (higher / less negative is better; `weights = (1.0,)`).
  - Constant unseen-gram floor `log₁₀(0.01 / total)` prevents `−∞` without backoff/smoothing.
  - Explain the Rearrangement Inequality note for `n = 1` (unigram scoring is analytically equivalent to frequency-rank matching).
- **3.4 Genetic operators (permutation-safe):**
  - **Selection:** `tools.selTournament(tournsize=k)` (default `k = 3`, follow-up `k = 8`). Scale-free (uses only rank order). Explicitly note **not elitist** — compensated by `HallOfFame(1)`.
  - **Crossover — OX (`tools.cxOrdered`, default):** Copy contiguous window from parent 1, fill remaining slots in parent 2's relative order. Preserves relative ordering. Include a short worked 6–8 letter diagram/example in LaTeX!
  - **Crossover — PMX (`tools.cxPartialyMatched`, optional):** Recombines around a window preserving *absolute positions* (ciphertext letter → plaintext letter!), which aligns directly with substitution-table semantics. Briefly mention `DESCRIPTION.md`'s implementation note on DEAP's position-array swap variant.
  - **Mutation — Swap (`tools.mutShuffleIndexes`, `indpb = 1/26`):** Visits each index and independently swaps with a uniformly chosen index. Expected ~1 swap per mutation (~36% no-op), acting as a local move.
- **3.5 The `(μ + λ)` evolutionary loop & restarts:**
  - Pseudocode block (`algorithm` or `listings`) showing `eaMuPlusLambda` with `mu = lambda_ = 300`, `ngen = 150`, `cxpb = 0.2`, `mutpb = 0.8`, `varOr` (important subtlety: **parents are chosen uniformly at random**; fitness acts only during survivor selection from `parents + offspring`!).
  - Mention why `(μ + λ)` was chosen over `eaSimple` (prevents losing good keys between generations; `DESCRIPTION.md` notes `eaSimple` stalled ~30%).
  - Restarts: `tries = 6` independent evolutions sharing one global `HallOfFame(1)` (`6 × (300 + 150 × 300) = 271,800` evaluations per `crack()`).
  - Compact defaults summary table (`\label{tab:ga_defaults}`).

---

### Section 4: Implementation
*Goal:* Concisely explain the software architecture and benchmark harness (keep dataset & cipher brief as requested; focus weight on cracking and benchmarking). (~1–1.5 pages)

- **4.1 Architecture overview:**
  - Small ASCII/TikZ dependency diagram from `DESCRIPTION.md`: `main.py → genetic_algorithm.py → ngram.py → corpus.py`, `main.py → cipher.py`.
- **4.2 Dataset acquisition & preparation (brief):**
  - `corpus.py`: Wolne Lektury fetch, boilerplate stripping, Unicode NFKD diacritic folding + explicit `ł→l` table, `a–z` only.
  - Author-disjoint train/test split table: 4 training books (`2,510,013` letters) vs. 2 test books (`762,500` letters); model size table (`n = 1..4`: `26`, `590`, `8,567`, `76,135` distinct grams).
- **4.3 Encryption & decryption (brief):**
  - `cipher.py`: `SubstitutionCipher` strategy pattern (`caesar` / `monoalphabetic`) using `str.maketrans`; `main.py encrypt` normalizes *before* encrypting so spaces/punctuation are stripped.
- **4.4 Cracking engine (`genetic_algorithm.py`, `main.py`):**
  - Key functions: `build_toolbox`, `crack`, `decrypt`, `key_to_string`, `decryption_key_from_encryption_key`.
  - Pre-normalization optimization (ciphertext normalized once in `build_toolbox` closure).
  - CLI (`encrypt`, `crack`, `benchmark`, `-v`/`-vv`, `--tries`, `--seed`).
  - Testing: mention `29` passing unit tests in `tests/` using offline `sample_text.py`.
  - Note limitation: `crack()` currently hard-codes `crossover="ordered"`, `cxpb=0.2`, `mutpb=0.8`, `tournament_size=3`; harness calls `build_toolbox` + `eaMuPlusLambda` directly to sweep them.
- **4.5 Benchmark harness & baselines (`benchmark_suite.py`, `plot_benchmarks.py`):**
  - Paired design (`MASTER_SEED = 42`, skipping first/last `500` chars of test corpus to avoid ISBN headers).
  - 12 forked worker processes with read-only copy-on-write globals (`_MODELS`, `_TEST_TEXT`, `_LAB1`).
  - Brief description of all 3 baselines (`lab1_freq_rank` calling `lab1.count_letters`, `lab1_affine_bf` fixing `chr(y + 97)` bug, equal-budget `hill_climb` at `271,800` evals).
  - Short summary table of all 6 experiments (`exp1`–`exp5` main run + `exp6` post-run follow-up) and why `exp3` & `exp4a–c` used `tries = 1` (to avoid `100%` ceiling saturation and measure real per-try stall rates).

---

### Section 5: Results and Discussion
*Goal:* Present the empirical story cleanly — **general main-run results first, then the fine-picked follow-up experiment**. (~3–4 pages, figure-rich)

- **5.1 N-gram order vs. baselines (`L = 25, 100, 500`)**
  - Table from `FINDINGS.md` §2 (`exp1_ngrams.csv`).
  - **Figure:** `01_ngrams_and_baselines.png` (`\label{fig:ngrams}`).
  - Discuss: `n = 1` ≈ `lab1_freq_rank` (~19–21%), `n = 2` jumps to `95.0%` (`6/8`) at `L = 500`, `n = 3` (`100.0%`, `8/8`, ~25% faster) & `n = 4` (`98.9%`, `7/8`). Highlight **bimodal-mean caveat**: `98.9%` is **not** one rare letter wrong — it is `7/8` exact `100.0%` runs plus `run_id = 5` stalled at `91.4%` (`43/500` wrong letters, `fitness_gap = −140.83`), motivating reporting mean alongside median, solve count, and outliers.
  - Discuss equal-budget `hill_climb` outperforming default GA at every `L ≥ 75` (`79.5%` vs. `47.3%` at `L = 100`; `100.0%` even at `n = 2` for `L = 500`).
- **5.2 Model identifiability vs. search failure**
  - **Figure:** `02_fitness_gap_diagnostics.png` (`\label{fig:gap}`).
  - Discuss `gap > 0` (model prefers wrong text): `7–8/8` at `L = 25` (unsolvable from n-grams alone) vs. `0/8` at `L = 500` for `n = 2..4` (pure search failure). At `L = 100, n = 4`, only `1/8` has `gap > 0` → mostly a search failure (confirmed by hill climbing).
- **5.3 Ciphertext length sweep & evaluation of `25 / 100 / 500`**
  - Table from `FINDINGS.md` §4 (`exp1` + `exp2`).
  - **Figure:** `03_length_sweep.png` (`\label{fig:lengths}`).
  - Answer explicitly: `25` too short (`~13.3/26` letters, underdetermined), `100` informative transition zone (`~20.8/26`), `500` good pass/fail target but saturated for tuning. Better trio: `75 / 150 / 500` or `100 / 200 / 500`. Threshold for `>95%`: `~150` (`hill_climb_n4`), `~200` (`ga_n4`), `~300` (`ga_n3`).
- **5.4 Affine vs. monoalphabetic baseline (`lab1`)**
  - Table from `FINDINGS.md` §7 (`exp5` vs. `exp1`).
  - **Figure:** `06_affine_vs_monoalphabetic.png` (`\label{fig:affine}`).
  - Discuss: `lab1_affine_bf` hits `100.0%` even at `25` chars (`0.007–0.052s`) on affine ciphertexts, but collapses to `2–5%` on monoalphabetic ciphertexts.
- **5.5 Crossover strategies: OX vs. PMX vs. mutation-only**
  - Table from `FINDINGS.md` §5 (`exp3_crossover.csv`, `tries = 1`, 24 paired runs).
  - **Figure:** `04_crossover_comparison.png` (`\label{fig:crossover}`).
  - Discuss: crossover lifts single-try solve rate (`50% → 67–75%` at `n = 4, L = 500`; `38% → 71%` at `n = 3, L = 500`). PMX is faster/more bimodal (higher median & `>95%` count, severe crashes when stalled); OX climbs smoothly with lower variance.
- **5.6 Hyperparameter sweeps (`L = 500, n = 4`)**
  - Tables from `FINDINGS.md` §6a–6d (`exp4_hparams.csv`).
  - **Figure:** `05_hyperparameter_sweeps.png` (`\label{fig:hparams}`).
  - Discuss: `cxpb = 0.2 / mutpb = 0.8` and `indpb = 1/26` are sharp optima (`cxpb = 1.0` and `indpb ≥ 4/26` collapse to `0/20`). `tournament_size` rose monotonically (`t = 2`: `0%` → `t = 10`: `90%` single-try). Fixed-budget `pop × gen × tries` showed `150` generations was under-converged for `t = 3` (`300×300×3`, `300×900×1`, `150×300×6`, `100×450×6` all hit `8/8`, while `300×50×18` hit `0/8`). Note explicitly where empirical evidence contradicted `DESCRIPTION.md`'s initial assumptions.
- **5.7 Follow-up Experiment (Post Main Run): `tournament_size = 8`, `300 × 150 × 6`**
  - Clearly frame as **additional research conducted after the main benchmark run** (`exp6_followup_tourn8.csv`, separate files, AC power; note it replaced a battery-throttled `tourn = 10, 300×300×3` draft).
  - Full table from `FINDINGS.md` §8 (both OX and PMX across all 6 lengths `L = 25..500`, 96 rows total).
  - **Figure:** `07_followup_tourn8.png` (`\label{fig:followup}`).
  - Discuss:
    - Keeping `6` restarts while boosting `t = 3 → 8` is a clear overall upgrade at the exact same compute/runtime (`48.4s` vs. `49.2s` at `L = 500`).
    - `L = 150`: OX jumped `65.2% (2/8)` → **`90.7% (7/8)`** (`+25.5` pp, paired `6/0/2`).
    - `L = 300`: OX jumped `98.7% (6/8)` → **`100.0% (8/8)`**, doubling per-try solve rate (`20.8% → 45.8%`).
    - `L = 500`: both OX (`70.8%` per-try) and PMX (`64.6%` per-try) hit **`100.0% (8/8)`**.
    - At `L = 100`, PMX (`58.4%`, `1/8`) beat OX (`41.0%`, `0/8`).
    - Highlight PMX's recurring bimodal outliers at `L = 200` and `L = 300` (`7/8` exact `100.0%` + `run_id = 5` at `29.5%` / `20.7%`).

---

### Section 6: Conclusion
*Goal:* Synthesize answers to the research objective, limitations, and concrete future work. (~0.5–0.8 page)

- **Main verdict:** The GA **meets and exceeds** the project criterion (`> 95%` accuracy at `500` chars) on held-out authors — `98.9%` (`7/8`) with defaults, and **`100.0%` (`8/8`)** with either `n = 3` or the tuned `tournament_size = 8` (`300×150×6`) configuration — while `lab1`'s affine/frequency tools fail on general monoalphabetic ciphers (`2–21%`).
- **Best configuration summary:**
  - Recommend `tournament_size = 8`, `cxpb = 0.2`, `mutpb = 0.8`, `indpb = 1/26`, `300×150×6`, `n = 4` (or `n = 3` for ~25% faster runs at `L = 500`).
  - Note OX vs. PMX trade-off (OX smoother at `L = 150–500`, PMX stronger at `L = 100` and faster initially but more bimodal).
- **Honest scientific finding (control group):** Equal-budget pairwise-swap hill climbing still beat the pure GA across `L = 100–200` (`79.5%` vs. `41–58%` at `100`; `99.8%` vs. `90.7%` at `150`), showing that a pure GA is viable but not the most eval-efficient standalone solver for monoalphabetic substitution.
- **Limitations:** Letters-only (no spaces/punctuation), Polish diacritic folding merges distinct letters (`ó/u`, `ż/ź/z`), constant floor without smoothing/backoff, small run count (`n = 8`) gives wide binomial CIs in the transition zone, single-threaded GA implementation.
- **Future work:**
  1. Expose `crossover`, `cxpb`/`mutpb`, and `tournament_size` as CLI/function arguments in `genetic_algorithm.py` and `main.py`, and consider updating default `tournament_size` from `3` to `8`.
  2. Build a **memetic hybrid** (GA global exploration + fast swap hill-climbing local polish).
  3. Add n-gram smoothing / Katz backoff and test cross-language generalization (e.g., English Project Gutenberg).
  4. Parallelize `toolbox.map` or implement incremental delta-scoring (only rescore n-grams touching the two swapped letters) for major speedups.
  5. Re-run `L = 100–200` with larger sample size (`30–50` runs) to narrow confidence intervals.

---

## 4. Build Checklist for `.tex` Authoring

- [ ] Fill in university logo, institution/faculty name, exact course name, Maks's full surname, student IDs, and submission date on the title page.
- [ ] Copy `data/benchmarks/plots/01_*.png` – `07_*.png` into the LaTeX project's `figures/` directory.
- [ ] Verify every table cell against `FINDINGS.md` (especially `exp6_followup_tourn8` with all 96 rows and `run_id = 5` outlier notes).
- [ ] Add a clean worked OX/PMX permutation crossover figure (TikZ or tabular) in Section 3.4.
- [ ] Include BibTeX entries for Picek et al. (2016), Fortin et al. / DEAP (2012), Goldberg (1989), Goldberg & Lingle (1985), Wolne Lektury, and Project Gutenberg (2024).
- [ ] Check compiled PDF for overfull hboxes, figure placement (`[H]` or `[htbp]`), Polish diacritic rendering, and cross-references (`\ref{fig:...}`, `\ref{tab:...}`).
