Project 5: Automated Cryptanalysis of Substitution Ciphers Using Genetic Algorithms

Description and Research Objective:
Implementation of a genetic algorithm in Python (using the DEAP framework) for
the evolutionary search of a substitution cipher key based on language n-gram
frequency matching.

Formal Threat Model:
Ciphertext-Only Attack (COA). Possession of ciphertext without knowledge of the
substitution alphabet key.

Scenario / Context:
Automation of message decryption in classical cryptanalysis tasks and Capture
The Flag (CTF) challenges.

Implementation Stages (Phases):

1. Generation of substitution ciphertexts;
2. Creation of an n-gram-based fitness function;
3. Configuration of crossover and mutation operators in DEAP;
4. Evolutionary recovery of the plaintext.

Attack Benchmark / Criterion:
Recovery of the plaintext with a character accuracy of > 95% for a ciphertext of 500 characters.

Dataset & Link:
Texts from the open digital library Wolne Lektury / Project Gutenberg –
https://wolnelektury.pl

Scientific Literature (IEEE/APA):

  - Picek, S. et al. (2016). Evolutionary algorithms for cryptanalysis: A
    survey. Applied Soft Computing.
  - Fortuna, S. (2021). DEAP: Distributed Evolutionary Algorithms in Python.
    GitHub Repository.
  - Project Gutenberg (2024). Free ebooks repository. https://www.gutenberg.org

---

# Technical documentation

How the idea above is realised in this repository. This is a university course
project: the attack runs offline against classical ciphers applied to
public-domain literature. Nothing live is targeted — the "adversary" is a
textbook monoalphabetic substitution and the only data are public books.

---

## 1. The problem

A monoalphabetic substitution cipher maps each plaintext letter to exactly one
ciphertext letter, so the key is a bijection on the alphabet — with 26 letters, a
permutation of `a..z`. The attack searches for the **decryption** direction
(ciphertext letter → plaintext letter), because recovering that *is* recovering
the plaintext.

The key space is `26! ≈ 4.03 × 10²⁶` (about 10¹⁰ years of brute force at 10⁹
keys/second), so the project treats the problem as **combinatorial optimisation
over permutations**, guided by a statistical model of the language. That is the
whole thesis: a good language model turns key search into a landscape with enough
structure for an evolutionary algorithm to climb.

**Success** is measured on the recovered *text*, not on the key:

```
accuracy = (# matching positions) / len(plaintext)     success = accuracy > 0.95
```

Text rather than key, because several different keys can decrypt a ciphertext to
the same string (see §6), making key equality both harsher and less meaningful.

**Threat model.** The attacker knows the ciphertext (letters only — no spaces, no
punctuation), the cipher family, and a corpus in the same language and register.
The attacker does not know the key, any crib, word boundaries, or message
structure. Two design consequences: the model must not depend on word boundaries
(they are destroyed before encryption), and the search must be global, because
the fitness signal only becomes informative once a substantial part of the key is
already correct.

---

## 2. How the pieces fit

| Module | Responsibility |
|---|---|
| `corpus.py` | Download books, strip licence boilerplate, fold Polish diacritics, reduce to `a-z` |
| `cipher.py` | Caesar and monoalphabetic ciphers (strategy pattern), stdlib only |
| `ngram.py` | Character n-gram model and its JSON serialisation |
| `genetic_algorithm.py` | Key encoding, DEAP toolbox, operators, `crack()` |
| `main.py` | CLI `encrypt` / `crack` / `benchmark`, accuracy metric |
| `tests/` | 29 unit tests; `sample_text.py` gives them an offline corpus |

Dependencies flow one way:

```
main.py ──► genetic_algorithm.py ──► ngram.py ──► corpus.py
   └────────────────────────────────────────────► cipher.py
```

`cipher.py` imports nothing local and needs no third-party packages. `deap` is
required only by `genetic_algorithm.py`; its tests skip themselves when it is
missing.

**Pipeline:**

```
books ──fetch──► data/corpus/{train,test}/*.txt
                      │ strip_boilerplate → normalize
                      ▼
              one a-z letter stream ──► NgramModel (counts) ──► data/*.json
                                              │ score(candidate)
plaintext ──normalize──► cipher ──► ciphertext (letters only)
                                              │
                                              ▼
                        GA: 300 keys × 150 generations, × 6 tries
                                              │ best key
                                              ▼
                              decrypt → recovered plaintext → accuracy
```

The brief's four phases map to `cipher.py` (+ `normalize`), `NgramModel.score`,
`build_toolbox`, and `crack()` respectively.

Everything under `data/` is git- and Docker-ignored, so the repository stays
reproducible from code plus URLs.

---

## 3. Normalisation: one alphabet everywhere

`corpus.ALPHABET` is exactly `a-z`; `KEY_LENGTH` is derived from it rather than
hard-coded, so the alphabet is the single source of truth for the cipher, the
model and the GA alike.

`normalize(text)` lowercases, folds diacritics, and keeps only `a-z`:

- **Folding** decomposes accented letters (Unicode NFKD) and drops combining
  marks, so `ą→a`, `ć→c`, `ż→z`, `ó→o`; an explicit table covers letters NFKD
  does not split (`ł→l`, `ß→ss`, `æ→ae`, `ø→o`, `œ→oe`, `đ→d`).
- **Why fold instead of keep:** the cipher only substitutes `a-z`, so any other
  character would pass through in clear and leak information. The cost is a mild
  flattening of the statistics (`ó`/`u` and `ż`/`ź`/`z` collapse into one symbol).

`strip_boilerplate` removes Project Gutenberg headers/footers and the Wolne
Lektury licence tail before normalisation, so the model is not trained on legal
prose.

**No word boundaries exist anywhere.** Normalisation deletes spaces, and
`main.py encrypt` normalises *before* encrypting. The model is trained on the same
kind of stream, so its n-grams run across word boundaries. This is deliberate: a
model trained on space-separated words would score candidates on features the
attack cannot observe.

---

## 4. The cipher

`SubstitutionCipher("caesar" | "monoalphabetic")` selects a strategy that draws
its key from the global `random` module at construction (so seeding makes it
reproducible), substitutes via `str.maketrans` over both cases, and leaves
non-letters untouched.

That last property is why `cipher.py` alone preserves spaces and punctuation —
the letters-only character of the attack comes from `main.py encrypt` normalising
first. Caesar exists as a sanity check; the genetic attack targets
`monoalphabetic` only.

---

## 5. N-gram language model

### What an n-gram is

A contiguous run of `n` symbols. For `thekeeper`, the trigrams are `the`, `hek`,
`eke`, `kee`, `eep`, `epe`, `per`; the quadgrams are `thek`, `heke`, `ekee`,
`keep`, `eepe`, `eper`.

The project uses **overlapping** windows, so a text of length `L` yields exactly
`L − n + 1` n-grams — 497 for a 500-letter ciphertext at `n = 4`. Non-overlapping
chunking would discard three quarters of the evidence.

`n = 4` is the default (quadgram model): specific enough to distinguish real
language, common enough to be observed often. `--n 3` is a one-flag experiment.

### Building it

`NgramModel.from_text` normalises the corpus and counts every overlapping window
into a `Counter`. Only observed n-grams are stored; the model is saved as JSON
`{"n": 4, "counts": {...}}`. Counts sum to the number of windows, not letters.

### Scoring

Probabilities are maximum-likelihood: `P(g) = count(g) / (L − n + 1)`, so they
sum to 1 over observed n-grams. This is a plain frequency model, not a
conditional one — because windows overlap, the score is a sum of correlated
terms, not a true likelihood. That is fine: it only has to *rank* candidates.

```51:58:ngram.py
    def score(self, letters: str) -> float:
        """Sum of n-gram log10 probabilities.

        ``letters`` must already be normalized (lowercase ``a-z`` only); the
        GA calls this thousands of times, so it skips re-normalizing.
        """
        n, get, floor = self.n, self._log_probs.get, self.floor
        return sum(get(letters[i : i + n], floor) for i in range(len(letters) - n + 1))
```

The score is `Σ log10 P(gram)`. Logarithms for two reasons: a product of 497
probabilities of order 10⁻² underflows (≈10⁻¹⁰⁰⁰, below the smallest double), and
a sum is cheaper and better behaved while preserving the ranking (`log` is
monotonic). Scores are therefore **negative and higher is better**, which is why
DEAP's fitness weights are `(1.0,)` — a maximisation problem.

**Unseen n-grams** get `floor = log10(0.01 / total)`, i.e. they are scored as if
seen one hundredth of a time. This prevents `−inf` and keeps the floor strictly
below the rarest observed n-gram, so an observation always beats an absence.

`score_per_ngram` divides by the window count for length-independent comparison;
it is used for display and tests only. The GA never needs it, since every
individual decrypts the *same* ciphertext.

### What it captures, and what it doesn't

It captures relative frequency of letter sequences, including across word
boundaries — enough to strongly prefer real morphology. It does not capture word
identity, syntax, semantics, punctuation or case. It is a **discriminator, not a
generator**.

There is **no smoothing beyond the constant floor, and no back-off**. A
plausible-but-unseen sequence is punished as hard as noise, which is the main
source of local optima (§10).

---

## 6. Key representation

An individual is a list of 26 integers forming a permutation of `0..25`:

```
individual[j] = i   means   ciphertext ALPHABET[j] → plaintext ALPHABET[i]
```

Position is a ciphertext letter, value is the plaintext letter assigned to it.
`key_to_string` renders it for humans; `decrypt` applies it via a translation
table, preserving case and leaving non-letters alone. Because it is a
character-for-character translation, `len(decrypt(c, k)) == len(c)` — which is
what makes the accuracy metric well defined.

`decryption_key_from_encryption_key` inverts the `cipher.py` convention
(plaintext → ciphertext), validating the permutation, so that
`decrypt(cipher(p, E), D)` returns `p`.

**Equivalent keys.** If a letter never occurs in the ciphertext, its entry cannot
affect the decryption: every permutation of those unused entries yields the
identical text and the identical fitness. A typical 500-letter excerpt misses
about four letters, giving `4! = 24` indistinguishable keys. Two consequences:
key-level accuracy would be capped well below 100 % (hence text accuracy is the
metric), and the fitness landscape contains large neutral plateaus on which the
GA wanders harmlessly.

---

## 7. The genetic algorithm

### Why a GA

The objective is a black-box function over a discrete, constrained space with no
gradient, a sparse signal and many local optima. A GA needs only a way to compare
two candidates, can hold a population of partial solutions, and permutation-safe
operators guarantee every offspring is a legal key without repair. The simpler
alternative — hill climbing over swap neighbours — is the control group named in
`TODO.md` and is *not* implemented here.

### Encoding and fitness

`creator.create("KeyFitness", base.Fitness, weights=(1.0,))` and
`KeyIndividual(list, ...)` (guarded by `hasattr` so repeated imports are safe).
Genotype is the 26-int list, phenotype the decrypted text, fitness is maximised.

Evaluation decrypts the candidate and scores it against the model. The ciphertext
is normalised **once** in `build_toolbox` and captured in the closure, so each
evaluation is one `str.translate` plus 497 dictionary lookups. Evaluation is
deterministic — no noise term — so a run is reproducible given the seed.

Population 0 is uniformly random, typically ~4 % letter accuracy.

### Selection: tournament

`selTournament(tournsize=3)` builds each winner by drawing three individuals
uniformly with replacement and keeping the fittest. It is scale-free: it uses
only the ordering, never the numeric gap, so even a nearly flat landscape yields
a preference.

With a pool of 600 (300 parents + 300 offspring) the pressure is deliberately
**mild**: the best individual gets roughly 1.5 expected copies per generation
against 0.5 for the average, and about two thirds of the pool is never selected.
Strong pressure would converge prematurely on a 30 %-accurate optimum; weak
pressure would waste evaluations.

Tournament selection is **not elitist** — the best individual can be lost.
`crack` compensates with `tools.HallOfFame(1)`, which records the best individual
ever evaluated regardless of the population.

### Crossover: OX (default)

Order crossover (`cxOrdered`), suited to permutations where *relative order*
carries meaning. Two cut points are chosen; a window of one parent is copied into
the child at the same positions, and the remaining positions are filled in the
other parent's order, skipping values already present. It preserves a contiguous
block plus the relative order of the rest, and always yields a valid permutation.

Verified against a from-scratch Goldberg OX reference on 3000 random cases
(sizes 6–26): identical children, always valid, window always carried verbatim.
So OX here is the standard operator, not a variant.

### Crossover: PMX (optional)

Partially matched crossover (`cxPartialyMatched`, `crossover="pmx"`) preserves
*absolute positions* instead: copy a window, then repair duplicates by following
the mapping implied by that window until each value escapes it.

Applied with `cxpb = 0.2`, so about 20 % of offspring per generation come from
mating and 80 % from mutation.

> **Implementation note.** DEAP's `cxPartialyMatched` is not a literal
> copy-and-repair implementation: it maintains position arrays and performs
> in-place swaps over the window. The result is always a valid permutation, and
> it still recombines around the chosen window, but the child does not always
> contain the other parent's window verbatim. Irrelevant for correctness here;
> only matters if reproducing a textbook PMX trace. `cxOrdered` has no such
> caveat.

### Mutation: swap

`mutShuffleIndexes(indpb=1/26)` visits each position and, independently with
probability `indpb`, swaps it with a uniformly chosen different position. Since it
only swaps, it is permutation-safe.

At `indpb = 1/26` the expected number of swaps is 1 (two genes moved), with about
a 36 % chance of no change at all. This is a deliberate *local* move: a child is a
near-neighbour of its parent, so the GA behaves as a population of parallel local
searches. A larger `indpb` would turn mutation into re-randomisation and destroy
accumulated progress.

### The (μ + λ) loop

`eaMuPlusLambda` with `mu = lambda_ = 300`, `ngen = 150`, `cxpb = 0.2`,
`mutpb = 0.8`:

```
evaluate(population)
for gen in 1..150:
    offspring = varOr(population, 300, cxpb=0.2, mutpb=0.8)
    evaluate(offspring)
    halloffame.update(offspring)
    population = select(population + offspring, mu=300)
```

`varOr` picks one operator per offspring: crossover (0.20, first child kept),
mutation (0.80), or reproduction (0.00, since the probabilities sum to 1). Two
things worth stating because they are easy to misread: **parents are drawn
uniformly at random**, not by fitness (fitness acts only at survivor selection),
and an offspring never results from both operators — they are alternatives.

The `+` matters: survivors are chosen from parents **and** children together, so
a good key survives indefinitely instead of being replaced. The source records
that plain `eaSimple` stalled near 30 % accuracy on 500-letter texts, which is why
`(μ + λ)` was adopted.

### Restarts

`crack()` runs `tries = 6` fully independent evolutions with fresh random
populations, keeping a global `HallOfFame(1)` across all of them. The rationale is
empirical: a single run converges in ~150 generations but lands in a local optimum
roughly one time in three, and extending a run does not escape it (6 × 150 solved
40/40 test texts; 3 × 300 solved 38/40). The failure mode is *stalling*, not slow
convergence, so restarts are the cheaper remedy. Since `HallOfFame` keeps the
maximum, more tries can only improve the result, never worsen it.

### Hyperparameters

| Parameter | Default | Where |
|---|---|---|
| `population_size` (`mu`) | 300 | `crack` |
| `generations` | 150 | `crack` |
| `tries` | 6 | `crack`, `--tries` |
| `cxpb` / `mutpb` | 0.2 / 0.8 | `crack` (literals) |
| `crossover` | `"ordered"` | `build_toolbox` |
| `swap_probability` (`indpb`) | `1/26` | `build_toolbox` |
| `tournament_size` | 3 | `build_toolbox` |
| `n` | 4 | `NgramModel.from_text`, `ngram.py --n` |
| `length` / `runs` / `seed` | 500 / 20 / 0 | `main.py benchmark` |

`cxpb`/`mutpb` are hard-coded inside `crack` and not exposed on the CLI — the
first thing to change when experimenting.

### Cost

45 300 evaluations per try (300 initial + 150 × 300), 271 800 per `crack` call,
about 1.35 × 10⁸ n-gram lookups. Single-threaded; `toolbox.map` defaults to the
builtin `map`, so parallelising evaluations is the obvious speed-up and does not
change the algorithm.

---

## 8. Running it

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt      # deap>=1.4,<2

# training corpus: four books by different authors
python corpus.py fetch pan-tadeusz lalka-tom-pierwszy lalka-tom-drugi quo-vadis \
    --dest data/corpus/train
# held-out corpus: other authors, never used for the model
python corpus.py fetch przedwiosnie chlopi-czesc-pierwsza-jesien --dest data/corpus/test

python ngram.py build --n 4 --corpus data/corpus/train --out data/pl_quadgrams.json

python main.py encrypt "Litwo! Ojczyzno moja! Ty jesteś jak zdrowie..."
python main.py crack data/pl_quadgrams.json "<ciphertext>"         # add -v / -vv for detail
python main.py benchmark data/pl_quadgrams.json data/corpus/test --runs 20 --length 500
```

`corpus.py fetch` takes a Wolne Lektury slug (expanded to a `.txt` URL) or any
full `http(s)` URL, e.g. a Project Gutenberg `.txt.utf-8`.

`encrypt` normalises *before* encrypting, which is what makes the demo faithful to
the threat model. `-v` shows the best text of every try; `-vv` adds every 10th
generation. In benchmark mode the verbose block prints the true key (derived from
the known pair, with `.` for absent letters) next to the found one, plus both
fitness values — the cleanest way to see whether the search converged or merely
plateaued.

---

## 9. Benchmark methodology

Per run: pick a random offset in the concatenated test corpus, take a 500-letter
excerpt, encrypt it with a **fresh random** key, discard the key, run `crack` on
the ciphertext alone, then compare the recovered text to the truth letter by
letter. Excerpts may overlap; the point is a random sample of positions. Each run
records accuracy and wall-clock time to `data/benchmark.csv`, and the summary line
reports mean, median and the `>95 %` count.

The metric is positional character agreement. Useful baselines: a random key
scores ≈1/26 ≈ 3.8 %; permuting two key entries already costs only a few percent,
so the scale is compressed at the top — 95 % means "at most a couple of rare
letters wrong", not "the key is right". That is exactly why 95 % was chosen: it
corresponds to an essentially readable message.

**The model is built only from `data/corpus/train`, and excerpts come only from
`data/corpus/test`, written by different authors.** This prevents the score from
being inflated by memorised text: the attack must generalise from "Polish
literature in general" to "this author's Polish", which is the realistic
ciphertext-only setting. Training and cracking the same text would be an invalid
experiment, and is done only in unit tests where the goal is code correctness.

`--seed` (default 0) seeds the **global** `random` module, which makes the cipher
keys, the excerpt offsets *and* the GA reproducible, since DEAP operators draw
from the same module.

---

## 10. Behaviour of the fitness landscape

The score degrades smoothly and monotonically as the key is corrupted, so there is
a usable gradient. But the relationship is far from linear near the top: a couple
of wrong entries still score close to the optimum, which is why the last letters
are hardest and why 95 % accuracy is reachable while the key is still imperfect.

At the other end, a fully random key scores essentially the all-floor value —
almost no quadgram in its output was ever observed in training. **The signal only
switches on once a fair part of the key is already correct**, which is the
fundamental difficulty: the landscape is nearly flat over most of the space and
steep only near the optimum.

That shape explains the local optima. With no back-off, a frequent ciphertext
letter mapped to the wrong-but-plausible plaintext produces text whose windows are
all unseen and therefore scored at the floor; the only way forward is to fix that
letter *and* the others it interacts with simultaneously, so individually helpful
swaps are neutral or negative and the search stalls. The ~1-in-3 failure rate is
the observed rate of that stalling, and restarts are the countermeasure. The
neutral plateaus from unused letters (§6) are the benign counterpart: they cost
evaluations but no accuracy.

---

## 11. Design decisions

| Decision | Rationale |
|---|---|
| Letters only, 26 symbols | Fixed-size permutation key; no leakage of punctuation or word structure; one alphabet shared by corpus, cipher and model |
| Diacritics folded | The cipher substitutes only `a-z`; unfolded diacritics would pass through in clear |
| Overlapping n-grams | `L − n + 1` windows instead of `L / n` — four times the evidence at `n = 4` |
| `n = 4` default | Specific enough to distinguish language, common enough to be observed |
| log10 sums, not products | Avoids underflow while preserving the ranking |
| Constant floor for unseen n-grams | Prevents `−inf` and keeps observed > unseen, without a back-off table |
| Permutation-safe operators | Every offspring is a legal key; no repair step |
| Maximising fitness | `weights=(1.0,)`; "less negative is better" |
| `(μ + λ)` over `eaSimple` | Parents survive, so progress is not discarded each generation |
| 6 short restarts over 1 long run | The failure mode is stalling, not slow convergence |
| `HallOfFame` | Guarantees the returned key is the best ever evaluated despite non-elitist selection |
| Accuracy on text, not key | Unused letters make key equality unattainable and meaningless |
| Train/test split by author | Measures generalisation, not memorisation |
| `data/` ignored by git and Docker | Corpora and models are large, derived, and downloadable |

---

## 12. Limitations

**Cryptanalytic.** Only monoalphabetic substitution over 26 letters —
polyalphabetic, homophonic and transposition ciphers are out of scope. The attack
assumes the plaintext matches the corpus in language and register. It deliberately
ignores word boundaries, punctuation and message structure, discarding information
a human cryptanalyst would use. Short ciphertexts are not addressed: the 500-letter
criterion is a given, and finding the shortest viable length is still open.

**Model.** No smoothing beyond the constant floor and no back-off, so rare-but-valid
sequences are punished as hard as noise. Folding diacritics merges distinct Polish
letters, slightly blurring the statistics. A single global model means no
per-author or per-genre adaptation.

**Experimental.** Twenty runs give a wide confidence interval on the mean; the
median and the `>95 %` count are more robust summaries. Results are only
comparable at the same seed and corpus. Accuracy is character-level, so it rewards
long stretches of correctly decrypted frequent letters and under-weights rare
ones. **There is no control group yet** (frequency analysis or hill climbing at an
equal evaluation budget), so the claim that a GA is a good choice is not yet
empirically supported — `TODO.md` item 2. Timings are machine-dependent.

---

## 13. Where to change what

| Goal | Change |
|---|---|
| Try PMX | `build_toolbox(crossover="pmx")` |
| Tune population / generations / restarts | `crack(...)`, `--tries` |
| Tune crossover/mutation balance | the `cxpb`/`mutpb` literals in `crack` (not exposed) |
| Tune mutation strength | `build_toolbox(swap_probability=...)` |
| Tune selection pressure | `build_toolbox(tournament_size=...)` |
| Change n-gram order | `ngram.py build --n 3`, or `NgramModel.from_text(n=3)` |
| Add smoothing / back-off | `NgramModel.__init__`, `log_prob`, `floor` |
| Add elitism explicitly | `crack`: re-inject the try's best each generation |
| Parallelise | `toolbox.register("map", pool.map)` in `build_toolbox` |
| Add a baseline | new module beside `genetic_algorithm.py`, reusing the toolbox's evaluate |
| Plot fitness per generation | `crack(verbose=2)` already collects a `Logbook`; export instead of printing |
| Change ciphertext length | `main.py benchmark --length` (requires `len(test_text) > length`) |

---

## 14. Glossary

| Term | Meaning here |
|---|---|
| **n-gram** | Contiguous run of `n` letters; the unit of the model (unigram, bigram, trigram, quadgram for `n` = 1–4) |
| **Corpus** | The normalised concatenation of the training `.txt` files |
| **Ciphertext-only attack (COA)** | Attacker has only the ciphertext — no key, no crib |
| **Key** | A permutation of `a..z`, always in the decryption direction |
| **Individual / gene** | One candidate key (a 26-int list) / one entry of it |
| **Population / generation** | 300 individuals / one round of variation, evaluation and selection |
| **Fitness** | Sum of n-gram log10 probabilities of the decrypted text; higher is better |
| **Tournament selection** | Draw `k` individuals at random, keep the fittest |
| **OX / PMX** | Order crossover (preserves relative order) / partially matched crossover (preserves absolute positions) |
| **Mutation** | Random swap of two genes; keeps the individual a permutation |
| **`(μ + λ)`** | Choose the next `μ` survivors from `μ` parents plus `λ` offspring |
| **Elitism** | Guaranteeing the best individual survives; not in the tournament, provided by `HallOfFame` |
| **Local optimum / plateau** | A key no single swap improves / a set of keys with identical fitness |
| **Restart** | A fresh independent run; 6 per `crack` call |
| **Floor** | The log-probability given to an n-gram never seen in training |

---

## 15. References

Project brief: Picek et al. (2016), *Evolutionary algorithms for cryptanalysis: A
survey*, Applied Soft Computing; Fortuna (2021), *DEAP*; Project Gutenberg (2024);
Wolne Lektury.

Operators and framework, as cited by DEAP's own docstrings: Goldberg (1989),
*Genetic Algorithms in Search, Optimization and Machine Learning* (OX); Goldberg &
Lingle (1985), *Alleles, loci, and the traveling salesman problem* (PMX); Fortin et
al. (2012), *DEAP: Evolutionary algorithms made easy*, JMLR 13, 2171–2175.
