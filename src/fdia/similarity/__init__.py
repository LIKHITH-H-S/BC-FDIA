"""Pairwise cosine similarity of client model updates, with a rolling multi-round history.

This package holds the similarity layer of the finalized architecture, separate from any graph:

    client model updates (dW)
            |
            v
    pairwise cosine similarity, unique pairs i < j
            |
            v
    rolling history of the last 5 completed rounds
            |
            v
    rolling average, for the graph builder to consume

Nothing here thresholds, ranks, selects neighbours, builds an edge or classifies a client.
"""
from .rolling import (                                    # noqa: F401
    WINDOW,
    RollingSimilarity,
    SimilarityObserver,
    cosine_similarity,
    pair_key,
    pairwise_similarities,
)
