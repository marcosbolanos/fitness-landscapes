from __future__ import annotations

from dataclasses import dataclass
import csv
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


@dataclass(frozen=True)
class Observation:
    dataset_name: str
    additive_effect: float
    observed_effect: float
    epsilon: float
    sign_epistasis: bool
    reciprocal_sign_epistasis: bool


def generate_plots(observations_csv: Path, plots_dir: Path) -> None:
    observations = read_observations(observations_csv)
    groups = group_observations(observations)
    plots_dir.mkdir(parents=True, exist_ok=True)

    plot_observed_vs_additive(groups, plots_dir / "observed_vs_additive.png")
    plot_epsilon_histograms(groups, plots_dir / "epsilon_histograms.png")
    plot_absolute_epistasis(groups, plots_dir / "absolute_epistasis_by_dataset.png")


def read_observations(path: Path) -> list[Observation]:
    observations: list[Observation] = []
    with path.open() as f:
        for row in csv.DictReader(f):
            observations.append(
                Observation(
                    dataset_name=row["dataset_name"],
                    additive_effect=float(row["additive_effect"]),
                    observed_effect=float(row["observed_effect"]),
                    epsilon=float(row["epsilon"]),
                    sign_epistasis=row["sign_epistasis"] == "1",
                    reciprocal_sign_epistasis=row["reciprocal_sign_epistasis"] == "1",
                )
            )
    return observations


def group_observations(observations: list[Observation]) -> dict[str, list[Observation]]:
    groups: dict[str, list[Observation]] = {}
    for observation in observations:
        groups.setdefault(observation.dataset_name, []).append(observation)
    return dict(sorted(groups.items()))


def plot_observed_vs_additive(
    groups: dict[str, list[Observation]],
    out_path: Path,
) -> None:
    figure, axes = plt.subplots(
        len(groups),
        1,
        figsize=(8, 3.0 * len(groups)),
        constrained_layout=True,
    )

    for axis, dataset_name in zip(axes, groups):
        observations = groups[dataset_name]
        additive = [observation.additive_effect for observation in observations]
        observed = [observation.observed_effect for observation in observations]
        colors = [point_color(observation) for observation in observations]

        axis.scatter(additive, observed, s=18, c=colors, alpha=0.7, edgecolors="none")
        low = min(additive + observed)
        high = max(additive + observed)
        padding = (high - low) * 0.08
        axis.plot([low - padding, high + padding], [low - padding, high + padding], "k--")
        axis.set_xlim(low - padding, high + padding)
        axis.set_ylim(low - padding, high + padding)
        axis.set_title(f"{dataset_name} (n={len(observations)})")
        axis.set_xlabel("additive expected effect")
        axis.set_ylabel("observed double effect")
        axis.grid(True, alpha=0.25)

    figure.suptitle("Observed double effect vs additive expected effect")
    figure.savefig(out_path, dpi=180)
    plt.close(figure)


def point_color(observation: Observation) -> str:
    if observation.reciprocal_sign_epistasis:
        return "#9334e6"
    if observation.sign_epistasis:
        return "#d93025"
    return "#1a73e8"


def plot_epsilon_histograms(
    groups: dict[str, list[Observation]],
    out_path: Path,
) -> None:
    figure, axes = plt.subplots(
        len(groups),
        1,
        figsize=(8, 2.4 * len(groups)),
        constrained_layout=True,
    )

    for axis, dataset_name in zip(axes, groups):
        values = [observation.epsilon for observation in groups[dataset_name]]
        axis.hist(values, bins=32, color="#1a73e8", alpha=0.75)
        axis.axvline(0.0, color="black", linestyle="--", linewidth=1)
        axis.set_title(f"{dataset_name} (n={len(values)})")
        axis.set_xlabel("epsilon")
        axis.set_ylabel("count")
        axis.grid(True, axis="y", alpha=0.25)

    figure.suptitle("Epistasis epsilon distributions")
    figure.savefig(out_path, dpi=180)
    plt.close(figure)


def plot_absolute_epistasis(
    groups: dict[str, list[Observation]],
    out_path: Path,
) -> None:
    dataset_names = list(groups.keys())
    values = [
        [abs(observation.epsilon) for observation in groups[dataset_name]]
        for dataset_name in dataset_names
    ]

    figure, axis = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
    axis.boxplot(values, labels=dataset_names, showfliers=True)
    axis.set_title("Absolute epistasis by dataset")
    axis.set_xlabel("dataset")
    axis.set_ylabel("absolute epsilon")
    axis.grid(True, axis="y", alpha=0.25)
    figure.savefig(out_path, dpi=180)
    plt.close(figure)
