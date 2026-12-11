"""Substitution keys as DEAP individuals.

Representation
--------------
An individual is a permutation of ``range(26)`` read as a *decryption* key:

    individual[j] == i   means   ciphertext letter ALPHABET[j] -> plaintext ALPHABET[i]

Permutation-safe operators keep every individual a valid key:

* crossover: ``tools.cxOrdered`` (OX) or ``tools.cxPartialyMatched`` (PMX)
* mutation:  ``tools.mutShuffleIndexes`` — swaps letter pairs
* selection: tournament

"""

import random
from collections.abc import Sequence

from deap import algorithms, base, creator, tools

from corpus import ALPHABET, normalize
from ngram import NgramModel

__all__ = [
    "KEY_LENGTH",
    "key_to_string",
    "decrypt",
    "decryption_key_from_encryption_key",
    "random_key",
    "build_toolbox",
    "crack",
]

KEY_LENGTH = len(ALPHABET)

if not hasattr(creator, "KeyFitness"):
    creator.create("KeyFitness", base.Fitness, weights=(1.0,))
if not hasattr(creator, "KeyIndividual"):
    creator.create("KeyIndividual", list, fitness=creator.KeyFitness)

_CROSSOVERS = {"ordered": tools.cxOrdered, "pmx": tools.cxPartialyMatched}


def key_to_string(key: Sequence[int]) -> str:
    """Plaintext letters for ciphertext ``a..z``, e.g. ``'qwerty...'``."""
    return "".join(ALPHABET[i] for i in key)


def decrypt(ciphertext: str, key: Sequence[int]) -> str:
    """Apply a decryption key; keeps case and leaves non-letters untouched."""
    plain = key_to_string(key)
    table = str.maketrans(ALPHABET + ALPHABET.upper(), plain + plain.upper())
    return ciphertext.translate(table)


def decryption_key_from_encryption_key(encryption_key: str) -> list[int]:
    """Convert a ``cipher.py``-style key (plain ``a..z`` -> ``encryption_key``)."""
    if sorted(encryption_key) != list(ALPHABET):
        raise ValueError("encryption key must be a permutation of a-z")
    return [encryption_key.index(c) for c in ALPHABET]


def random_key(rng: random.Random | None = None) -> list[int]:
    return (rng or random).sample(range(KEY_LENGTH), KEY_LENGTH)


def build_toolbox(
    ciphertext: str,
    model: NgramModel,
    *,
    crossover: str = "ordered",
    swap_probability: float = 1 / KEY_LENGTH,
    tournament_size: int = 3,
) -> base.Toolbox:
    """Register population init, fitness and genetic operators for one ciphertext.

    DEAP operators use the global ``random`` module, so seed it before
    evolving if you need repeatable runs.
    """
    try:
        mate = _CROSSOVERS[crossover]
    except KeyError as error:
        raise ValueError(f"crossover must be one of {sorted(_CROSSOVERS)}") from error

    letters = normalize(ciphertext)
    if len(letters) < model.n:
        raise ValueError(f"ciphertext needs at least {model.n} letters")

    def evaluate(individual: Sequence[int]) -> tuple[float]:
        return (model.score(decrypt(letters, individual)),)

    toolbox = base.Toolbox()
    toolbox.register("indices", random.sample, range(KEY_LENGTH), KEY_LENGTH)
    toolbox.register("individual", tools.initIterate, creator.KeyIndividual, toolbox.indices)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("evaluate", evaluate)
    toolbox.register("mate", mate)
    toolbox.register("mutate", tools.mutShuffleIndexes, indpb=swap_probability)
    toolbox.register("select", tools.selTournament, tournsize=tournament_size)
    return toolbox


def crack(
    ciphertext: str,
    model: NgramModel,
    population_size: int = 300,
    generations: int = 150,
    tries: int = 6,
    verbose: int = 0,
) -> list[int]:
    """Evolve a decryption key for ``ciphertext`` and return the best one found.

    ``verbose=1`` prints the best text of every try, ``verbose=2`` also every
    10th generation inside each try.
    """
    toolbox = build_toolbox(ciphertext, model)
    best = tools.HallOfFame(1)
    # (mu + lambda) keeps good keys between generations; plain eaSimple often got
    # stuck around 30% accuracy on 500-letter texts. One run still ends in a local
    # optimum about 1 time in 3 and more generations don't help, so we take the
    # best of several shorter tries (6 x 150 solved 40/40 test texts, 3 x 300 38/40).
    stats = None
    if verbose >= 2:
        stats = tools.Statistics()
        stats.register("best", lambda keys: max(keys, key=lambda k: k.fitness.values))

    for attempt in range(1, tries + 1):
        population = toolbox.population(n=population_size)
        try_best = tools.HallOfFame(1)
        _, log = algorithms.eaMuPlusLambda(
            population, toolbox, mu=population_size, lambda_=population_size,
            cxpb=0.2, mutpb=0.8, ngen=generations, stats=stats, halloffame=try_best, verbose=False,
        )
        best.update(try_best)
        if verbose >= 2:
            print(f"  try {attempt}")
            for generation, key in zip(log.select("gen"), log.select("best")):
                if generation % 10 == 0:
                    print(f"    gen {generation:3}: fitness {key.fitness.values[0]:8.1f}  {decrypt(ciphertext, key)[:60]}")
        if verbose:
            key = try_best[0]
            print(f"  try {attempt}: fitness {key.fitness.values[0]:8.1f}  {decrypt(ciphertext, key)[:60]}")
    return best[0]
