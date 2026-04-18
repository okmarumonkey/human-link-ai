from __future__ import annotations

import pandas as pd
from node2vec import Node2Vec


def generate_embeddings(
    graph,
    dimensions: int = 16,
    walk_length: int = 20,
    num_walks: int = 60,
    workers: int = 1,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate Node2Vec embeddings for each user node."""
    node2vec = Node2Vec(
        graph,
        dimensions=dimensions,
        walk_length=walk_length,
        num_walks=num_walks,
        workers=workers,
        seed=seed,
        quiet=True,
        weight_key="weight",
    )
    model = node2vec.fit(window=5, min_count=1, batch_words=32)
    embedding_rows = []
    for node_id in graph.nodes():
        vector = model.wv[str(node_id)]
        row = {"user_id": node_id}
        for idx, value in enumerate(vector):
            row[f"dim_{idx}"] = float(value)
        embedding_rows.append(row)
    return pd.DataFrame(embedding_rows)
