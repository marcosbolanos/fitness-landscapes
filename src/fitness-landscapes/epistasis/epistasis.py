from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import csv
import json
from pathlib import Path
from typing import Iterable

import numpy as np
from sklearn.linear_model import LinearRegression


@dataclass(frozen=True)
class Dataset:
    name: str
    sequences: np.ndarray
    fitness: np.ndarray


@dataclass(frozen=True)
class AnalysisResult:
    dataset_name: str
    reference_sequence: str
    total_variants: int
    mutation_order_counts: dict[int, int]
    single_mutations_total: int
    unique_single_mutation_features: int
    combined_variants_total: int
    combined_variants_evaluable: int
    combined_variants_excluded_missing_single: int
    mae: float | None
    rmse: float | None
    r2: float | None


def hamming(a: str, b: str) -> int:
    return sum(c1 != c2 for c1, c2 in zip(a, b))


def hamming_medoid(sequences: list[str]) -> tuple[str, int]:
    best_seq: str | None = None
    best_score = float("inf")

    for x in sequences:
        score = sum(hamming(x, y) for y in sequences)
        if score < best_score:
            best_score = score
            best_seq = x

    assert best_seq is not None
    return best_seq, int(best_score)


def load_dataset(path: Path) -> Dataset:
    """Load one dataset directory containing exactly one *-x-init.npy and one *-y-init.npy."""
    x_files = list(path.glob("*-x-init.npy"))
    y_files = list(path.glob("*-y-init.npy"))

    assert len(x_files) == 1, f"Expected one x file in {path}, found {len(x_files)}"
    assert len(y_files) == 1, f"Expected one y file in {path}, found {len(y_files)}"

    sequences = np.load(x_files[0], allow_pickle=False)
    fitness = np.load(y_files[0], allow_pickle=False)

    assert sequences.ndim == 1
    assert fitness.ndim == 1
    assert len(sequences) == len(fitness)
    assert sequences.dtype.kind in {"U", "S", "O"}
    assert np.issubdtype(fitness.dtype, np.floating)

    sequences = sequences.astype(str)
    fitness = fitness.astype(np.float64)

    return Dataset(name=path.name, sequences=sequences, fitness=fitness)


def load_all_datasets(root: Path) -> list[Dataset]:
    dataset_dirs = sorted([p for p in root.iterdir() if p.is_dir()])
    return [load_dataset(d) for d in dataset_dirs]


def mutation_features(sequence: str, reference: str) -> tuple[str, ...]:
    muts: list[str] = []
    for i, (ref_aa, aa) in enumerate(zip(reference, sequence), start=1):
        if aa != ref_aa:
            muts.append(f"{ref_aa}{i}{aa}")
    return tuple(muts)


def consensus_reference(sequences: np.ndarray) -> str:
    seq_len = len(sequences[0])
    consensus_chars: list[str] = []
    for i in range(seq_len):
        counter = Counter(seq[i] for seq in sequences)
        consensus_chars.append(counter.most_common(1)[0][0])
    return "".join(consensus_chars)


def fit_single_mutation_lr(
    single_mutation_rows: list[tuple[str, float]],
) -> tuple[LinearRegression, dict[str, int]]:
    features = sorted({mut for mut, _ in single_mutation_rows})
    feature_index = {mut: i for i, mut in enumerate(features)}

    x = np.zeros((len(single_mutation_rows), len(features)), dtype=np.float64)
    y = np.zeros((len(single_mutation_rows),), dtype=np.float64)

    for row_i, (mut, value) in enumerate(single_mutation_rows):
        x[row_i, feature_index[mut]] = 1.0
        y[row_i] = value

    model = LinearRegression(fit_intercept=True)
    model.fit(x, y)
    return model, feature_index


def encode_variant(mutations: Iterable[str], feature_index: dict[str, int]) -> np.ndarray:
    x = np.zeros((len(feature_index),), dtype=np.float64)
    for mut in mutations:
        x[feature_index[mut]] = 1.0
    return x


def analyze_dataset(dataset: Dataset) -> AnalysisResult:
    reference = consensus_reference(dataset.sequences)
    sequences_list = dataset.sequences.tolist()

    mut_lists = [mutation_features(seq, reference) for seq in sequences_list]
    orders = np.array([len(muts) for muts in mut_lists], dtype=np.int32)

    mutation_order_counts: dict[int, int] = {}
    for order in np.unique(orders):
        mutation_order_counts[int(order)] = int(np.sum(orders == order))

    single_idx = np.where(orders == 1)[0]
    combined_idx = np.where(orders >= 2)[0]

    single_rows: list[tuple[str, float]] = []
    for i in single_idx:
        muts = mut_lists[int(i)]
        assert len(muts) == 1
        single_rows.append((muts[0], float(dataset.fitness[int(i)])))

    if len(single_rows) == 0:
        return AnalysisResult(
            dataset_name=dataset.name,
            reference_sequence=reference,
            total_variants=len(dataset.sequences),
            mutation_order_counts=mutation_order_counts,
            single_mutations_total=0,
            unique_single_mutation_features=0,
            combined_variants_total=len(combined_idx),
            combined_variants_evaluable=0,
            combined_variants_excluded_missing_single=len(combined_idx),
            mae=None,
            rmse=None,
            r2=None,
        )

    model, feature_index = fit_single_mutation_lr(single_rows)

    evaluable_preds: list[float] = []
    evaluable_true: list[float] = []
    excluded_missing_single = 0

    for i in combined_idx:
        muts = mut_lists[int(i)]
        if any(mut not in feature_index for mut in muts):
            excluded_missing_single += 1
            continue

        x = encode_variant(muts, feature_index)
        pred = float(model.predict(x.reshape(1, -1))[0])
        evaluable_preds.append(pred)
        evaluable_true.append(float(dataset.fitness[int(i)]))

    if len(evaluable_true) == 0:
        mae = None
        rmse = None
        r2 = None
    else:
        y_true = np.array(evaluable_true, dtype=np.float64)
        y_pred = np.array(evaluable_preds, dtype=np.float64)
        err = y_pred - y_true
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err**2)))
        ss_res = float(np.sum((y_true - y_pred) ** 2))
        ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
        r2 = None if ss_tot == 0.0 else float(1.0 - ss_res / ss_tot)

    return AnalysisResult(
        dataset_name=dataset.name,
        reference_sequence=reference,
        total_variants=len(dataset.sequences),
        mutation_order_counts=mutation_order_counts,
        single_mutations_total=len(single_rows),
        unique_single_mutation_features=len(feature_index),
        combined_variants_total=len(combined_idx),
        combined_variants_evaluable=len(evaluable_true),
        combined_variants_excluded_missing_single=excluded_missing_single,
        mae=mae,
        rmse=rmse,
        r2=r2,
    )


def print_result(result: AnalysisResult) -> None:
    print(f"\n=== {result.dataset_name} ===")
    print(f"reference_length={len(result.reference_sequence)}")
    print(f"total_variants={result.total_variants}")

    order_summary = ", ".join(
        [f"{k}-mut:{v}" for k, v in sorted(result.mutation_order_counts.items())]
    )
    print(f"mutation_order_counts: {order_summary}")

    print(f"single_mutation_variants={result.single_mutations_total}")
    print(f"unique_single_mutations={result.unique_single_mutation_features}")
    print(f"combined_variants_total={result.combined_variants_total}")
    print(f"combined_variants_evaluable={result.combined_variants_evaluable}")
    print(
        "combined_variants_excluded_missing_single="
        f"{result.combined_variants_excluded_missing_single}"
    )

    if result.mae is None:
        print("prediction_metrics: unavailable")
    else:
        print(
            "prediction_metrics: "
            f"MAE={result.mae:.6f}, RMSE={result.rmse:.6f}, R2={result.r2:.6f}"
        )


def result_to_flat_row(result: AnalysisResult) -> dict[str, str | int | float | None]:
    row: dict[str, str | int | float | None] = {
        "dataset_name": result.dataset_name,
        "reference_length": len(result.reference_sequence),
        "total_variants": result.total_variants,
        "single_mutation_variants": result.single_mutations_total,
        "unique_single_mutations": result.unique_single_mutation_features,
        "combined_variants_total": result.combined_variants_total,
        "combined_variants_evaluable": result.combined_variants_evaluable,
        "combined_variants_excluded_missing_single": result.combined_variants_excluded_missing_single,
        "mae": result.mae,
        "rmse": result.rmse,
        "r2": result.r2,
    }
    for order, count in sorted(result.mutation_order_counts.items()):
        row[f"count_{order}_mut"] = count
    return row


def write_summary_csv(results: list[AnalysisResult], out_path: Path) -> None:
    flat_rows = [result_to_flat_row(r) for r in results]
    fieldnames_set: set[str] = set()
    for row in flat_rows:
        fieldnames_set.update(row.keys())

    base_fields = [
        "dataset_name",
        "reference_length",
        "total_variants",
        "single_mutation_variants",
        "unique_single_mutations",
        "combined_variants_total",
        "combined_variants_evaluable",
        "combined_variants_excluded_missing_single",
        "mae",
        "rmse",
        "r2",
    ]
    mut_fields = sorted([k for k in fieldnames_set if k.startswith("count_")])
    fieldnames = base_fields + [k for k in mut_fields if k not in base_fields]

    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in flat_rows:
            writer.writerow(row)


def write_summary_json(results: list[AnalysisResult], out_path: Path) -> None:
    payload: list[dict[str, object]] = []
    for r in results:
        payload.append(
            {
                "dataset_name": r.dataset_name,
                "reference_sequence": r.reference_sequence,
                "reference_length": len(r.reference_sequence),
                "total_variants": r.total_variants,
                "mutation_order_counts": r.mutation_order_counts,
                "single_mutation_variants": r.single_mutations_total,
                "unique_single_mutations": r.unique_single_mutation_features,
                "combined_variants_total": r.combined_variants_total,
                "combined_variants_evaluable": r.combined_variants_evaluable,
                "combined_variants_excluded_missing_single": r.combined_variants_excluded_missing_single,
                "mae": r.mae,
                "rmse": r.rmse,
                "r2": r.r2,
            }
        )
    with out_path.open("w") as f:
        json.dump(payload, f, indent=2)


def main() -> None:
    root = Path("data/inputs/prospero_datasets")
    out_dir = Path("outputs/epistasis")
    out_dir.mkdir(parents=True, exist_ok=True)
    datasets = load_all_datasets(root)

    print(f"Loaded {len(datasets)} datasets from {root}")
    for d in datasets:
        print(
            f"- {d.name}: n={len(d.sequences)}, seq_len={len(d.sequences[0])}, "
            f"y_shape={d.fitness.shape}, y_dtype={d.fitness.dtype}"
        )

    results: list[AnalysisResult] = []
    for d in datasets:
        result = analyze_dataset(d)
        results.append(result)
        print_result(result)

    csv_path = out_dir / "summary.csv"
    json_path = out_dir / "summary.json"
    write_summary_csv(results, csv_path)
    write_summary_json(results, json_path)
    print(f"\nWrote CSV summary: {csv_path}")
    print(f"Wrote JSON summary: {json_path}")


if __name__ == "__main__":
    main()
