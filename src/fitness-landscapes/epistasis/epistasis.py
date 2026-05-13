from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import csv
import json
from pathlib import Path

import numpy as np

from plots import generate_plots


MutationState = tuple[tuple[int, str], ...]
ZERO_TOLERANCE = 1e-12


@dataclass(frozen=True)
class Dataset:
    name: str
    sequences: np.ndarray
    fitness: np.ndarray


@dataclass(frozen=True)
class Step:
    position: int
    residue: str
    node_index: int


@dataclass(frozen=True)
class EpistasisSummary:
    count: int
    mean: float | None
    mean_abs: float | None
    rms: float | None
    minimum: float | None
    maximum: float | None
    positive_count: int
    negative_count: int
    zero_count: int
    sign_epistasis_count: int
    reciprocal_sign_epistasis_count: int


@dataclass(frozen=True)
class EpistasisObservation:
    dataset_name: str
    origin_index: int
    target_index: int
    first_index: int
    second_index: int
    additive_effect: float
    observed_effect: float
    epsilon: float
    sign_epistasis: bool
    reciprocal_sign_epistasis: bool


@dataclass(frozen=True)
class AnalysisResult:
    dataset_name: str
    reference_sequence: str
    total_variants: int
    mutation_order_counts: dict[int, int]
    hamming_one_edges: int
    hamming_square_observations: int
    epistasis: EpistasisSummary
    observations: list[EpistasisObservation]


def load_dataset(path: Path) -> Dataset:
    x_files = list(path.glob("*-x-init.npy"))
    y_files = list(path.glob("*-y-init.npy"))

    sequences = np.load(x_files[0], allow_pickle=False).astype(str)
    fitness = np.load(y_files[0], allow_pickle=False).astype(np.float64)

    return Dataset(name=path.name, sequences=sequences, fitness=fitness)


def load_all_datasets(root: Path) -> list[Dataset]:
    dataset_dirs = sorted([p for p in root.iterdir() if p.is_dir()])
    return [load_dataset(d) for d in dataset_dirs]


def consensus_reference(sequences: np.ndarray) -> str:
    seq_len = len(sequences[0])
    consensus_chars: list[str] = []
    for i in range(seq_len):
        counter = Counter(seq[i] for seq in sequences)
        consensus_chars.append(counter.most_common(1)[0][0])
    return "".join(consensus_chars)


def mutation_state(sequence: str, reference: str) -> MutationState:
    state: list[tuple[int, str]] = []
    for position, (reference_residue, residue) in enumerate(zip(reference, sequence)):
        if residue != reference_residue:
            state.append((position, residue))
    return tuple(state)


def remove_position(
    state: MutationState,
    state_positions: set[int],
    position: int,
) -> MutationState:
    if position not in state_positions:
        return state
    return tuple(mutation for mutation in state if mutation[0] != position)


def apply_step(
    state_by_position: dict[int, str],
    position: int,
    residue: str,
    reference: str,
) -> MutationState:
    next_state = dict(state_by_position)
    if residue == reference[position]:
        next_state.pop(position, None)
    else:
        next_state[position] = residue
    return tuple(sorted(next_state.items()))


def apply_two_steps(
    state: MutationState,
    first: Step,
    second: Step,
    reference: str,
) -> MutationState:
    state_by_position = dict(state)
    state_after_first = apply_step(
        state_by_position,
        first.position,
        first.residue,
        reference,
    )
    return apply_step(
        dict(state_after_first),
        second.position,
        second.residue,
        reference,
    )


def step_order_change(
    origin_positions: set[int],
    position: int,
    residue: str,
    reference: str,
) -> int:
    if residue == reference[position]:
        return -1
    if position not in origin_positions:
        return 1
    return 0


def build_hamming_one_neighbors(
    sequences: list[str],
    states: list[MutationState],
) -> list[list[Step]]:
    seq_len = len(sequences[0])
    neighbors: list[list[Step]] = [[] for _ in sequences]
    positions_by_state = [{position for position, _ in state} for state in states]

    for position in range(seq_len):
        groups: dict[MutationState, list[int]] = defaultdict(list)
        for node_index, state in enumerate(states):
            groups[remove_position(state, positions_by_state[node_index], position)].append(
                node_index
            )

        for group in groups.values():
            for left_offset, left_index in enumerate(group):
                for right_index in group[left_offset + 1 :]:
                    left_residue = sequences[left_index][position]
                    right_residue = sequences[right_index][position]
                    neighbors[left_index].append(Step(position, right_residue, right_index))
                    neighbors[right_index].append(Step(position, left_residue, left_index))

    return neighbors


def sign(value: float) -> int:
    if value < -ZERO_TOLERANCE:
        return -1
    if value > ZERO_TOLERANCE:
        return 1
    return 0


def summarize_epistasis(
    values: list[float],
    sign_count: int,
    reciprocal_count: int,
) -> EpistasisSummary:
    if len(values) == 0:
        return EpistasisSummary(
            count=0,
            mean=None,
            mean_abs=None,
            rms=None,
            minimum=None,
            maximum=None,
            positive_count=0,
            negative_count=0,
            zero_count=0,
            sign_epistasis_count=0,
            reciprocal_sign_epistasis_count=0,
        )

    array = np.array(values, dtype=np.float64)
    return EpistasisSummary(
        count=len(values),
        mean=float(np.mean(array)),
        mean_abs=float(np.mean(np.abs(array))),
        rms=float(np.sqrt(np.mean(array**2))),
        minimum=float(np.min(array)),
        maximum=float(np.max(array)),
        positive_count=int(np.sum(array > ZERO_TOLERANCE)),
        negative_count=int(np.sum(array < -ZERO_TOLERANCE)),
        zero_count=int(np.sum(np.abs(array) <= ZERO_TOLERANCE)),
        sign_epistasis_count=sign_count,
        reciprocal_sign_epistasis_count=reciprocal_count,
    )


def count_mutation_orders(states: list[MutationState]) -> dict[int, int]:
    counter = Counter(len(state) for state in states)
    return dict(sorted(counter.items()))


def summarize_observations(observations: list[EpistasisObservation]) -> EpistasisSummary:
    return summarize_epistasis(
        [observation.epsilon for observation in observations],
        sum(observation.sign_epistasis for observation in observations),
        sum(observation.reciprocal_sign_epistasis for observation in observations),
    )


def analyze_dataset(dataset: Dataset) -> AnalysisResult:
    reference = consensus_reference(dataset.sequences)
    sequences = dataset.sequences.tolist()
    states = [mutation_state(sequence, reference) for sequence in sequences]
    state_to_index = {state: index for index, state in enumerate(states)}
    observed_orders = {len(state) for state in states}
    neighbors = build_hamming_one_neighbors(sequences, states)

    observations: list[EpistasisObservation] = []
    observed_diagonals: set[tuple[int, int]] = set()

    for origin_index, origin_steps in enumerate(neighbors):
        origin_state = states[origin_index]
        origin_positions = {position for position, _ in origin_state}
        origin_fitness = float(dataset.fitness[origin_index])

        for first_offset, first in enumerate(origin_steps):
            for second in origin_steps[first_offset + 1 :]:
                if first.position == second.position:
                    continue

                target_order = (
                    len(origin_state)
                    + step_order_change(
                        origin_positions,
                        first.position,
                        first.residue,
                        reference,
                    )
                    + step_order_change(
                        origin_positions,
                        second.position,
                        second.residue,
                        reference,
                    )
                )
                if target_order not in observed_orders:
                    continue

                target_state = apply_two_steps(origin_state, first, second, reference)
                target_index = state_to_index.get(target_state)
                if target_index is None:
                    continue

                diagonal = tuple(sorted((origin_index, target_index)))
                if diagonal in observed_diagonals:
                    continue
                observed_diagonals.add(diagonal)

                first_fitness = float(dataset.fitness[first.node_index])
                second_fitness = float(dataset.fitness[second.node_index])
                target_fitness = float(dataset.fitness[target_index])

                additive_effect = (
                    first_fitness
                    - origin_fitness
                    + second_fitness
                    - origin_fitness
                )
                observed_effect = target_fitness - origin_fitness
                epsilon = observed_effect - additive_effect

                first_effect_at_origin = first_fitness - origin_fitness
                first_effect_after_second = target_fitness - second_fitness
                second_effect_at_origin = second_fitness - origin_fitness
                second_effect_after_first = target_fitness - first_fitness

                first_sign_changes = sign(first_effect_at_origin) != sign(
                    first_effect_after_second
                )
                second_sign_changes = sign(second_effect_at_origin) != sign(
                    second_effect_after_first
                )

                sign_epistasis = first_sign_changes or second_sign_changes
                reciprocal_sign_epistasis = first_sign_changes and second_sign_changes

                observations.append(
                    EpistasisObservation(
                        dataset_name=dataset.name,
                        origin_index=origin_index,
                        target_index=target_index,
                        first_index=first.node_index,
                        second_index=second.node_index,
                        additive_effect=additive_effect,
                        observed_effect=observed_effect,
                        epsilon=epsilon,
                        sign_epistasis=sign_epistasis,
                        reciprocal_sign_epistasis=reciprocal_sign_epistasis,
                    )
                )

    hamming_one_edges = sum(len(node_neighbors) for node_neighbors in neighbors) // 2
    epistasis = summarize_observations(observations)

    return AnalysisResult(
        dataset_name=dataset.name,
        reference_sequence=reference,
        total_variants=len(dataset.sequences),
        mutation_order_counts=count_mutation_orders(states),
        hamming_one_edges=hamming_one_edges,
        hamming_square_observations=epistasis.count,
        epistasis=epistasis,
        observations=observations,
    )


def print_result(result: AnalysisResult) -> None:
    print(f"\n=== {result.dataset_name} ===")
    print(f"reference_length={len(result.reference_sequence)}")
    print(f"total_variants={result.total_variants}")

    order_summary = ", ".join(
        [f"{k}-mut:{v}" for k, v in sorted(result.mutation_order_counts.items())]
    )
    print(f"mutation_order_counts: {order_summary}")
    print(f"hamming_one_edges={result.hamming_one_edges}")
    print(f"hamming_square_observations={result.hamming_square_observations}")

    if result.epistasis.count == 0:
        print("epistasis_metrics: unavailable")
    else:
        print(
            "epistasis_metrics: "
            f"mean={result.epistasis.mean:.6f}, "
            f"mean_abs={result.epistasis.mean_abs:.6f}, "
            f"RMS={result.epistasis.rms:.6f}, "
            f"min={result.epistasis.minimum:.6f}, "
            f"max={result.epistasis.maximum:.6f}"
        )
        print(
            "epistasis_sign_counts: "
            f"positive={result.epistasis.positive_count}, "
            f"negative={result.epistasis.negative_count}, "
            f"zero={result.epistasis.zero_count}, "
            f"sign_epistasis={result.epistasis.sign_epistasis_count}, "
            "reciprocal_sign_epistasis="
            f"{result.epistasis.reciprocal_sign_epistasis_count}"
        )


def result_to_flat_row(result: AnalysisResult) -> dict[str, str | int | float | None]:
    row: dict[str, str | int | float | None] = {
        "dataset_name": result.dataset_name,
        "reference_length": len(result.reference_sequence),
        "total_variants": result.total_variants,
        "hamming_one_edges": result.hamming_one_edges,
        "hamming_square_observations": result.hamming_square_observations,
        "epistasis_mean": result.epistasis.mean,
        "epistasis_mean_abs": result.epistasis.mean_abs,
        "epistasis_rms": result.epistasis.rms,
        "epistasis_min": result.epistasis.minimum,
        "epistasis_max": result.epistasis.maximum,
        "epistasis_positive_count": result.epistasis.positive_count,
        "epistasis_negative_count": result.epistasis.negative_count,
        "epistasis_zero_count": result.epistasis.zero_count,
        "sign_epistasis_count": result.epistasis.sign_epistasis_count,
        "reciprocal_sign_epistasis_count": result.epistasis.reciprocal_sign_epistasis_count,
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
        "hamming_one_edges",
        "hamming_square_observations",
        "epistasis_mean",
        "epistasis_mean_abs",
        "epistasis_rms",
        "epistasis_min",
        "epistasis_max",
        "epistasis_positive_count",
        "epistasis_negative_count",
        "epistasis_zero_count",
        "sign_epistasis_count",
        "reciprocal_sign_epistasis_count",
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
                "hamming_one_edges": r.hamming_one_edges,
                "hamming_square_observations": r.hamming_square_observations,
                "epistasis": {
                    "count": r.epistasis.count,
                    "mean": r.epistasis.mean,
                    "mean_abs": r.epistasis.mean_abs,
                    "rms": r.epistasis.rms,
                    "minimum": r.epistasis.minimum,
                    "maximum": r.epistasis.maximum,
                    "positive_count": r.epistasis.positive_count,
                    "negative_count": r.epistasis.negative_count,
                    "zero_count": r.epistasis.zero_count,
                    "sign_epistasis_count": r.epistasis.sign_epistasis_count,
                    "reciprocal_sign_epistasis_count": (
                        r.epistasis.reciprocal_sign_epistasis_count
                    ),
                },
            }
        )
    with out_path.open("w") as f:
        json.dump(payload, f, indent=2)


def observation_to_row(
    observation: EpistasisObservation,
) -> dict[str, str | int | float]:
    return {
        "dataset_name": observation.dataset_name,
        "origin_index": observation.origin_index,
        "target_index": observation.target_index,
        "first_index": observation.first_index,
        "second_index": observation.second_index,
        "additive_effect": observation.additive_effect,
        "observed_effect": observation.observed_effect,
        "epsilon": observation.epsilon,
        "sign_epistasis": int(observation.sign_epistasis),
        "reciprocal_sign_epistasis": int(observation.reciprocal_sign_epistasis),
    }


def write_observations_csv(results: list[AnalysisResult], out_path: Path) -> None:
    fieldnames = [
        "dataset_name",
        "origin_index",
        "target_index",
        "first_index",
        "second_index",
        "additive_effect",
        "observed_effect",
        "epsilon",
        "sign_epistasis",
        "reciprocal_sign_epistasis",
    ]

    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            for observation in result.observations:
                writer.writerow(observation_to_row(observation))


def main() -> None:
    root = Path("data/inputs/prospero_datasets")
    out_dir = Path("data/outputs/epistasis")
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
    observations_path = out_dir / "observations.csv"
    write_summary_csv(results, csv_path)
    write_summary_json(results, json_path)
    write_observations_csv(results, observations_path)
    generate_plots(observations_path, out_dir / "plots")
    print(f"\nWrote CSV summary: {csv_path}")
    print(f"Wrote JSON summary: {json_path}")
    print(f"Wrote observation CSV: {observations_path}")
    print(f"Wrote plots: {out_dir / 'plots'}")


if __name__ == "__main__":
    main()
