# Genetic substitution cracker

This repository is experimenting with genetic
algorithms and classical substitution ciphers.

## Modules

- `cipher.py` – Caesar and monoalphabetic substitution ciphers.
- `corpus.py` – downloads Wolne Lektury / Project Gutenberg texts, strips
  license boilerplate and normalizes to `a-z` (Polish diacritics folded).
- `ngram.py` – n-gram language model; scores how "language-like" a text is.
- `genetic_algorithm.py` – substitution keys as DEAP permutation individuals,
  with OX/PMX crossover, swap mutation and n-gram fitness; `crack()` runs
  DEAP's (mu + lambda) algorithm a few times and keeps the best key.
- `main.py` – command line: `encrypt`, `crack`, `benchmark`.

## Run locally

```text
python -m venv .venv
```

Activate the virtual environment using the command appropriate for your
operating system, then install dependencies:

```text
python -m pip install -r requirements.txt
python -m unittest discover
```

The cipher module itself uses only the Python standard library. DEAP is
required for the genetic-algorithm code and its tests.

## Corpus and n-gram model

Fetch books by Wolne Lektury slug (or any full `.txt` URL) into separate
train and test folders, then build a quadgram model from the train part only.
Test books are by other authors, so the benchmark never sees training text:

```text
python corpus.py fetch pan-tadeusz lalka-tom-pierwszy lalka-tom-drugi quo-vadis --dest data/corpus/train
python corpus.py fetch przedwiosnie chlopi-czesc-pierwsza-jesien --dest data/corpus/test
python corpus.py stats data/corpus/train
python ngram.py build --n 4 --corpus data/corpus/train --out data/pl_quadgrams.json
python ngram.py score data/pl_quadgrams.json "Litwo! Ojczyzno moja!"
```

Everything under `data/` is git- and docker-ignored.

## Cracking

The attack is ciphertext-only and works on letters only: `encrypt` drops
spaces and punctuation, so word boundaries are not leaked.

```text
python main.py encrypt "Litwo! Ojczyzno moja! Ty jesteś jak zdrowie..."
python main.py crack data/pl_quadgrams.json "<ciphertext>"
python main.py benchmark data/pl_quadgrams.json data/corpus/test --runs 20 --length 500
```

`benchmark` encrypts random 500-letter excerpts of the test texts with random
keys, cracks them and writes letter accuracy per run to `data/benchmark.csv`.
`--seed` (default 0) makes the whole run repeatable. Add `-v` to see the
best text of every GA try and the found key next to the true one, or `-vv`
to also see every 10th generation of each try.

## Docker

```text
docker build -t gsc .
docker run --rm gsc                                   # run tests (default)
docker run --rm -v "$PWD/data:/app/data" gsc python corpus.py fetch pan-tadeusz --dest data/corpus/train
docker run --rm -v "$PWD/data:/app/data" gsc python ngram.py build --corpus data/corpus/train --out data/pl_quadgrams.json
docker run --rm -v "$PWD/data:/app/data" gsc python main.py benchmark data/pl_quadgrams.json data/corpus/test
```

Mount `./data` so downloaded corpora and models survive between runs.
