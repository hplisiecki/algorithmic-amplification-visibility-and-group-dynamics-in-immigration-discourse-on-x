"""Score hero, victim, and threat framing from tweet and seed embeddings."""
import argparse
import json
from pathlib import Path
import random

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.utils.extmath import randomized_svd

ROOT = Path(__file__).resolve().parents[1]
MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

REVISION = "86741b4e3f5cb7765a600d3a3d55a0f6a6cb443d"
SEED = 1111


def main(device=None):
    import torch
    from sentence_transformers import SentenceTransformer
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    data = pd.read_csv(ROOT / "data/prepared.csv", dtype={"id": "string", "author_id": "string"})
    seeds = json.loads((ROOT / "frame_seeds.json").read_text(encoding="utf-8"))
    assert {frame: len(sentences) for frame, sentences in seeds.items()} == {
        "victim": 9, "hero": 9, "threat": 12}
    assert all(isinstance(s, str) and s.strip() for sentences in seeds.values() for s in sentences)
    model = SentenceTransformer(MODEL, revision=REVISION, local_files_only=True, device=device)
    tweets = data.text_cleaned.tolist()
    seed_texts = [sentence for sentences in seeds.values() for sentence in sentences]
    seed_labels = [frame for frame, sentences in seeds.items() for _ in sentences]
    tweet_lengths = model.tokenizer(tweets, truncation=False, return_length=True)["length"]
    seed_lengths = model.tokenizer(seed_texts, truncation=False, return_length=True)["length"]
    if max(seed_lengths) > model.max_seq_length:
        raise ValueError("A seed exceeds the encoder input limit")
    embeddings = model.encode(tweets + seed_texts, batch_size=128, show_progress_bar=True,
                              convert_to_numpy=True, normalize_embeddings=False)
    if not np.isfinite(embeddings).all():
        raise ValueError("Nonfinite embeddings")
    # Centre all embeddings and identify their three largest shared components.
    embeddings = embeddings.astype(np.float64)
    mean = embeddings.mean(axis=0, keepdims=True)
    centered = embeddings - mean
    _, singular_values, components = randomized_svd(centered, n_components=3, random_state=SEED)
    # ABTT removes projections onto those components; then normalize each vector.
    residuals = centered - (centered @ components.T) @ components
    lengths = np.linalg.norm(residuals, axis=1, keepdims=True)
    if np.any(lengths <= np.finfo(float).eps):
        raise ValueError("Zero vector after ABTT")
    vectors = residuals / lengths
    # Average each frame's transformed seed vectors to obtain its centroid.
    frame_order = list(seeds)
    seed_vectors = vectors[len(tweets):]
    centroids = np.vstack([
        seed_vectors[np.array(seed_labels) == frame].mean(axis=0) for frame in frame_order
    ])
    scores = cosine_similarity(vectors[:len(tweets)], centroids)
    for column, frame in enumerate(frame_order):
        data[frame] = scores[:, column]
    assert data.id.is_unique and np.isfinite(scores).all()
    assert np.max(np.abs(scores)) <= 1 + 1e-10
    data.drop(columns=["text", "text_cleaned"]).to_csv(ROOT / "data/analysis.csv", index=False)
    report = {
        "model": MODEL, "revision": REVISION, "device": str(model.device), "seed": SEED,
        "max_seq_length": model.max_seq_length, "n_tweets": len(data),
        "seed_counts": {frame: len(sentences) for frame, sentences in seeds.items()},
        "seed_max_tokens": max(seed_lengths),
        "tweets_truncated": int(np.sum(np.array(tweet_lengths) > model.max_seq_length)),
        "max_tweet_tokens": max(tweet_lengths), "abtt_components": 3,
        "abtt_singular_values": singular_values.tolist(), "frame_order": frame_order,
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/framing.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Frame scores saved to data/analysis.csv.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default=None)
    main(parser.parse_args().device)
