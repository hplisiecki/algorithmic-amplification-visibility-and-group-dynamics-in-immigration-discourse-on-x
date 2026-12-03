"""Prepare tweet measurements, author controls, and the engagement component."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[1]
COUNTS = ["retweet_count", "reply_count", "like_count", "quote_count"]
CONTROLS = ["tweet_length", "hashtag_count", "mention_count", "followers_count"]


def minmax(series):
    """Scale a variable to [0, 1]; a constant variable becomes zero."""
    values = pd.to_numeric(series, errors="raise").astype(float)
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite values in {series.name}")
    minimum, maximum = float(values.min()), float(values.max())
    scaled = (values - minimum) / (maximum - minimum) if maximum > minimum else values * 0
    return scaled, {"min": minimum, "max": maximum, "constant": maximum == minimum}


def prepare(raw_path, profiles_path):
    # Read IDs as strings: large tweet IDs lose precision if converted to floats.
    raw = pd.read_csv(raw_path, dtype={"id": "string", "author_id": "string"})
    required = ["id", "author_id", "text", "text_cleaned", "downloaded_at",
                *COUNTS, "impression_count", "Fear", "Anger"]
    if not set(required).issubset(raw.columns):
        raise ValueError(f"Missing columns: {sorted(set(required) - set(raw.columns))}")
    # Keep input row numbers to resolve duplicate timestamps and document exclusions.
    raw["source_row"] = np.arange(len(raw))
    stages = [{"stage": "raw", "excluded": 0, "remaining": len(raw)}]
    exclusions = []
    def retain(data, keep, reason):
        """Apply one exclusion rule and record which observations it removes."""
        removed = data.loc[~keep, ["source_row", "id", "author_id"]].copy()
        removed["reason"] = reason
        exclusions.append(removed)
        kept = data.loc[keep].copy()
        stages.append({"stage": reason, "excluded": len(removed), "remaining": len(kept)})
        return kept
    invalid = raw[required].isna().any(axis=1)
    invalid |= raw.text_cleaned.astype("string[python]").str.strip().eq("").fillna(True)
    invalid |= ~raw.id.str.fullmatch(r"\d+", na=False)
    invalid |= ~raw.author_id.str.fullmatch(r"\d+", na=False)
    raw = retain(raw, ~invalid, "missing_required_input_or_invalid_id")
    # Keep the latest download for each ID, then for each cleaned text.
    raw["_download"] = pd.to_datetime(raw.downloaded_at, utc=True, format="mixed")
    raw = raw.sort_values(["_download", "source_row"], kind="stable")
    raw = retain(raw, ~raw.duplicated("id", keep="last"), "duplicate_tweet_id")
    raw = retain(raw, ~raw.duplicated("text_cleaned", keep="last"), "duplicate_cleaned_text")
    raw = raw.sort_values("source_row", kind="stable")
    profiles = json.loads(Path(profiles_path).read_text(encoding="utf-8"))
    authors = []
    for author_id, profile in profiles.items():
        metrics = ((profile.get("data") or {}).get("public_metrics") or {})
        authors.append({"author_id": str(author_id), "followers_count": metrics.get("followers_count")})
    authors = pd.DataFrame(authors).astype({"author_id": "string"})
    data = raw.merge(authors, on="author_id", how="left", validate="many_to_one", sort=False)
    data = retain(data, data.followers_count.notna(), "missing_profile_followers")
    data = data.reset_index(drop=True)
    # Explicit Python strings make the hashtag/mention regexes handle Polish letters.
    text = data.text.astype("string[python]")
    data["has_link"] = text.str.contains(r"https?://", na=False).astype(int)
    data["tweet_length"] = text.str.len()
    data["hashtag_count"] = text.str.count(r"#\w+")
    data["mention_count"] = text.str.count(r"@\w+")
    for column in [*COUNTS, "impression_count", *CONTROLS, "Fear", "Anger"]:
        data[column] = pd.to_numeric(data[column], errors="raise")
        if not np.isfinite(data[column]).all():
            raise ValueError(f"Nonfinite values in {column}")
    for column in [*COUNTS, "impression_count", "followers_count"]:
        if (data[column] < 0).any() or (data[column] % 1 != 0).any():
            raise ValueError(f"Invalid counts in {column}")
    scales = {}
    for column in [*COUNTS, *CONTROLS]:
        data[column + "_n"], scales[column] = minmax(data[column])
    reactions = data[[column + "_n" for column in COUNTS]].to_numpy(dtype=float)
    if len(reactions) < 2 or np.all(np.var(reactions, axis=0) == 0):
        raise ValueError("Engagement counts have no usable variation")
    pca = PCA(n_components=1, svd_solver="full")
    scores = pca.fit_transform(reactions)[:, 0]
    # PCA signs are arbitrary; orient this component toward greater engagement.
    orientation = 1 if np.corrcoef(scores, reactions.sum(axis=1))[0, 1] >= 0 else -1
    data["PCA1"] = scores * orientation
    assert data.id.is_unique and data.text_cleaned.is_unique
    columns = ["id", "author_id", "text", "text_cleaned", "created_at", "downloaded_at",
               "source_row", *COUNTS, "impression_count", "Fear", "Anger", "has_link",
               *CONTROLS, *[column + "_n" for column in [*COUNTS, *CONTROLS]], "PCA1"]
    data = data[[column for column in columns if column in data]]
    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)
    data.to_csv(ROOT / "data/prepared.csv", index=False)
    pd.concat(exclusions, ignore_index=True).to_csv(ROOT / "results/exclusions.csv", index=False)
    report = {
        "stages": stages, "n_tweets": len(data), "n_authors": int(data.author_id.nunique()),
        "scales": scales,
        "pca": {"variables": COUNTS, "coefficients": (pca.components_[0] * orientation).tolist(),
                "center": pca.mean_.tolist(), "orientation": orientation,
                "explained_variance_ratio": float(pca.explained_variance_ratio_[0]), "solver": "full"},
    }
    (ROOT / "results/data_preparation.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(data):,} tweets from {data.author_id.nunique():,} authors.")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-tweets", required=True, type=Path)
    parser.add_argument("--profiles", required=True, type=Path)
    args = parser.parse_args()
    prepare(args.raw_tweets, args.profiles)
