"""Create the descriptive tables, coefficient tables, and manuscript figures."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

ROOT = Path(__file__).resolve().parents[1]
COLORS = {"hero": "#2166ac", "victim": "#4dac26", "threat": "#d6604d"}

def save_figure(figure, name, directory):
    for extension in ["png", "pdf"]:
        figure.savefig(directory / f"{name}.{extension}", dpi=300, bbox_inches="tight")
    plt.close(figure)

def format_coefficients(data):
    # Round only the presentation table; the numerical CSV retains full precision.
    result = data[["model", "term", "B", "SE", "CI_low", "CI_high", "df", "p"]].copy()
    for column in ["B", "SE", "CI_low", "CI_high"]:
        result[column] = result[column].map(lambda value: f"{value:.3f}")
    result["df"] = result.df.map(lambda value: f"{value:.2f}")
    result["p"] = result.p.map(lambda value: "< .001" if value < .001 else f"{value:.3f}")
    return result

def component_slope_figure(output):
    """Plot each framing association over exposure for the four reaction outcomes."""
    curves = pd.read_csv(output / "component_marginal_curves.csv")
    figure, axes = plt.subplots(4, 3, figsize=(8, 8.4), sharex=True, sharey=True)
    for row, outcome in enumerate(["likes", "retweets", "replies", "quotes"]):
        for column, (frame, color) in enumerate(COLORS.items()):
            axis = axes[row, column]
            values = curves[curves.outcome.eq(outcome) & curves.frame.eq(frame)]
            x = np.log1p(values.impressions.to_numpy())
            axis.plot(x, values.B.to_numpy(), color=color)
            axis.fill_between(x, values.CI_low.to_numpy(), values.CI_high.to_numpy(), color=color, alpha=.2)
            axis.axhline(0, color=".4", linestyle="--", linewidth=.8)
            ticks = np.array([0, 10, 100, 1000, 10000, 100000])
            axis.set_xticks(np.log1p(ticks), ["0", "10", "100", "1k", "10k", "100k"])
            axis.tick_params(labelsize=8)
            if row == 0:
                axis.set_title(frame.title())
            if column == 0:
                axis.set_ylabel(outcome.title())
    figure.supxlabel("Impression count")
    figure.supylabel("Marginal framing association with rank-normalized outcome")
    figure.tight_layout()
    save_figure(figure, "component_framing_slopes", output / "figures")


def main():
    output = ROOT / "results"
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    config = json.loads((ROOT / "config.json").read_text())
    coefficients = pd.read_csv(output / "coefficients.csv")
    curves = pd.read_csv(output / "marginal_curves.csv")
    # Reconstruct the model-scale outcome and exposure for descriptive tables.
    data = pd.read_csv(ROOT / "data/analysis.csv", dtype={"id": "string", "author_id": "string"})
    data["engagement"] = norm.ppf((rankdata(data.PCA1, method="average")-.5)/len(data))
    logs = np.log1p(data.impression_count)
    data["exposure"] = (logs-logs.mean())/logs.std()
    variables = ["engagement", *config["frames"], "exposure", "Fear", "Anger", "has_link",
                 "tweet_length_n", "hashtag_count_n", "mention_count_n", "followers_count_n"]
    data[variables].agg(["mean", "std", "min", "max"]).T.to_csv(output / "descriptives.csv")
    format_coefficients(coefficients).to_csv(output / "coefficient_table.csv", index=False)
    coefficients[coefficients.model.str.startswith("component_")].to_csv(
        output / "component_coefficients.csv", index=False)
    coefficients[coefficients.model.eq("within_between")].to_csv(
        output / "within_between_coefficients.csv", index=False)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    figure, axes = plt.subplots(1, 3, figsize=(11, 4), sharex=True, sharey=True)
    for axis, (frame, color) in zip(axes, COLORS.items()):
        curve = curves[curves.frame.eq(frame)]
        # Position raw impression labels on the same log scale used by the moderator.
        x = np.log1p(curve.impressions.to_numpy())
        axis.plot(x, curve.B.to_numpy(), color=color)
        axis.fill_between(x, curve.CI_low.to_numpy(), curve.CI_high.to_numpy(), color=color, alpha=.2)
        axis.axhline(0, color=".4", linestyle="--", linewidth=1)
        ticks = np.array([0, 10, 100, 1000, 10000, 100000])
        axis.set_xticks(np.log1p(ticks), ["0", "10", "100", "1k", "10k", "100k"])
        axis.set_title(frame.title())
    axes[0].set_ylabel("Marginal association with engagement (INRT)")
    figure.supxlabel("Impression count")
    figure.tight_layout()
    save_figure(figure, "framing_slopes", figures)
    component_slope_figure(output)


if __name__ == "__main__":
    main()
