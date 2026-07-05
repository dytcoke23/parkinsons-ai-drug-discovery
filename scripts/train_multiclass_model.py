from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "docs" / "model_reports"

FINGERPRINT_SIZE = 2048
ADMET_COLUMNS = [
    "MW",
    "LogP",
    "H-Donors",
    "H-Acceptors",
    "TPSA",
    "Rotatable Bonds",
    "BBB Permeable",
    "GI Absorption",
]
RANDOM_STATE = 42
MAX_PER_CLASS = 500
TEST_SIZE = 0.2
ANCHOR_REPEAT = 1
MIN_CLASS_ROWS_WARNING = 25

TARGETS = {
    1: "MAO-B",
    2: "Alpha-Syn",
    3: "AChE",
    4: "GBA1",
    5: "LRRK2",
    6: "GLP-1R",
    7: "NLRP3",
    8: "A2A",
    9: "COMT",
}

SOURCES = {
    1: [
        {"path": "data/ml_ready/MAOB_Large_ML_READY.csv", "active_only": True},
        {"path": "data/ml_ready/MAO_B_BALANCED_DATASET.csv", "active_only": True},
    ],
    2: [
        {"path": "data/raw/alpha_syn_100_drugs.csv"},
        {"path": "data/candidates/ALPHA_SYN_FINAL_CANDIDATES.csv"},
        {"path": "data/ml_ready/AlphaSyn_Balanced_Dataset.csv", "active_only": True},
    ],
    3: [
        {"path": "data/ml_ready/AChE_Large_Balanced_Dataset.csv", "active_only": True},
        {"path": "data/raw/ache_100_drugs.csv", "max_standard_value_nm": 1000.0},
    ],
    4: [
        {"path": "data/ml_ready/GBA1_Balanced_Dataset.csv", "active_only": True},
        {"path": "data/raw/gba1_100_drugs.csv", "max_standard_value_nm": 1000.0},
    ],
    5: [
        {"path": "data/ml_ready/LRRK2_Balanced_Dataset.csv", "active_only": True},
        {"path": "data/raw/lrrk2_100_drugs.csv", "max_standard_value_nm": 1000.0},
    ],
    6: [
        {"path": "data/raw/glp1r_raw_data.csv", "max_standard_value_nm": 1000.0},
        {"path": "data/ml_ready/GLP1R_Wide_Dataset.csv", "active_only": True},
        {"path": "data/ml_ready/GLP1R_Balanced_Dataset.csv", "active_only": True},
    ],
    7: [
        {"path": "data/ml_ready/NLRP3_Rescue_Dataset.csv", "active_only": True},
        {"path": "data/raw/nlrp3_100_drugs.csv", "max_standard_value_nm": 1000.0},
    ],
    8: [
        {"path": "data/ml_ready/A2A_Balanced_Dataset.csv", "active_only": True},
        {"path": "data/raw/a2a_100_drugs.csv", "max_standard_value_nm": 1000.0},
    ],
    9: [
        {"path": "data/ml_ready/COMT_Balanced_API_Dataset.csv", "active_only": True},
        {"path": "data/raw/COMT_RAW_DATA.csv", "min_pchembl": 6.0},
    ],
}

BENCHMARK_ANCHORS = [
    {
        "name": "Safinamide",
        "target_id": 1,
        "smiles": "CC(C)NC(=O)C(C)NCc1ccc(OCc2cccc(F)c2)cc1",
    },
    {
        "name": "Rasagiline/P2B001",
        "target_id": 1,
        "smiles": "C#CCN[C@H]1CCc2ccccc12",
    },
    {
        "name": "Selegiline",
        "target_id": 1,
        "smiles": "C#CCN(C)C(C)Cc1ccccc1",
    },
    {
        "name": "Rivastigmine",
        "target_id": 3,
        "smiles": "CCN(C)C(=O)Oc1cccc(c1)[C@H](C)N(C)C",
    },
    {
        "name": "Sanguinine",
        "target_id": 3,
        "smiles": "CN1CC[C@]23C=C[C@H](O)C[C@H]2Oc4c(O)ccc(c34)C1",
    },
]


def smiles_column(df: pd.DataFrame) -> str | None:
    for column in ("SMILES", "smiles", "canonical_smiles"):
        if column in df.columns:
            return column
    return None


def canonical_smiles(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def filter_source(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    filtered = df.copy()

    if config.get("active_only") and "Label" in filtered.columns:
        filtered = filtered[filtered["Label"].astype(str).str.strip().eq("1")]

    if "min_pchembl" in config and "pchembl_value" in filtered.columns:
        pchembl = pd.to_numeric(filtered["pchembl_value"], errors="coerce")
        filtered = filtered[pchembl.ge(float(config["min_pchembl"]))]

    if "max_standard_value_nm" in config and "standard_value" in filtered.columns:
        values = pd.to_numeric(filtered["standard_value"], errors="coerce")
        filtered = filtered[values.le(float(config["max_standard_value_nm"]))]

    return filtered


def load_training_records() -> tuple[pd.DataFrame, list[str]]:
    records = []
    notes = []

    for target_id, configs in SOURCES.items():
        for config in configs:
            path = PROJECT_ROOT / config["path"]
            if not path.exists():
                notes.append(f"missing source: {config['path']}")
                continue

            df = pd.read_csv(path)
            smi_col = smiles_column(df)
            if smi_col is None:
                notes.append(f"no SMILES column: {config['path']}")
                continue

            filtered = filter_source(df, config)
            for smiles in filtered[smi_col].dropna():
                can = canonical_smiles(smiles)
                if can:
                    records.append(
                        {
                            "target_id": target_id,
                            "target_name": TARGETS[target_id],
                            "canonical_smiles": can,
                            "source": config["path"],
                        }
                    )

    raw = pd.DataFrame(records)
    if raw.empty:
        raise RuntimeError("No training records were loaded.")

    target_sets = raw.groupby("canonical_smiles")["target_id"].agg(lambda s: sorted(set(s)))
    conflict_smiles = set(target_sets[target_sets.map(len) > 1].index)
    if conflict_smiles:
        notes.append(f"dropped cross-target ambiguous molecules: {len(conflict_smiles)}")
        raw = raw[~raw["canonical_smiles"].isin(conflict_smiles)]

    deduped = raw.drop_duplicates(["canonical_smiles", "target_id"]).reset_index(drop=True)
    capped = []
    for target_id, group in deduped.groupby("target_id", sort=True):
        if len(group) > MAX_PER_CLASS:
            group = group.sample(n=MAX_PER_CLASS, random_state=RANDOM_STATE)
        capped.append(group)

    dataset = pd.concat(capped, ignore_index=True)
    return dataset.sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True), notes


def load_anchor_records() -> pd.DataFrame:
    records = []
    for anchor in BENCHMARK_ANCHORS:
        can = canonical_smiles(anchor["smiles"])
        if not can:
            raise RuntimeError(f"Invalid benchmark anchor SMILES: {anchor['name']}")
        target_id = int(anchor["target_id"])
        records.append(
            {
                "target_id": target_id,
                "target_name": TARGETS[target_id],
                "canonical_smiles": can,
                "source": "benchmark_anchor",
                "anchor_name": anchor["name"],
            }
        )
    return pd.DataFrame(records)


def featurize(smiles_values: pd.Series) -> tuple[np.ndarray, list[str]]:
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FINGERPRINT_SIZE)
    rows = []
    invalid = []

    for smiles in smiles_values:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            invalid.append(smiles)
            continue

        fingerprint = np.asarray(generator.GetFingerprintAsNumPy(mol), dtype=np.float32)
        mw = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)
        hbd = Lipinski.NumHDonors(mol)
        hba = Lipinski.NumHAcceptors(mol)
        tpsa = Descriptors.TPSA(mol)
        rot_bonds = Lipinski.NumRotatableBonds(mol)
        bbb_permeable = 1.0 if (tpsa <= 90 and 0.4 <= logp <= 6.0 and mw <= 400) else 0.0
        gi_absorption = 1.0 if (tpsa <= 142 and -2.0 <= logp <= 6.5) else 0.0
        admet = np.asarray(
            [mw, logp, hbd, hba, tpsa, rot_bonds, bbb_permeable, gi_absorption],
            dtype=np.float32,
        )
        rows.append(np.concatenate((fingerprint, admet)))

    if invalid:
        raise RuntimeError(f"Invalid canonical SMILES during featurization: {invalid[:5]}")

    return np.vstack(rows), invalid


def scaffold_smiles(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return "invalid"

    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    if scaffold:
        return scaffold

    canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
    return f"acyclic:{canonical}"


def build_model() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=500,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight="balanced_subsample",
        min_samples_leaf=1,
        oob_score=True,
    )


def add_anchor_repeats(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_anchor: np.ndarray,
    y_anchor: np.ndarray,
    anchor_repeat: int,
) -> tuple[np.ndarray, np.ndarray]:
    if anchor_repeat <= 0:
        return X_train, y_train

    return (
        np.vstack((X_train, np.repeat(X_anchor, repeats=anchor_repeat, axis=0))),
        np.concatenate((y_train, np.repeat(y_anchor, repeats=anchor_repeat, axis=0))),
    )


def top_k_accuracy(model: RandomForestClassifier, X_test: np.ndarray, y_test: np.ndarray, k: int) -> float:
    probabilities = model.predict_proba(X_test)
    classes = np.asarray(model.classes_, dtype=int)
    width = min(k, probabilities.shape[1])
    top_indices = np.argsort(probabilities, axis=1)[:, -width:]
    top_classes = classes[top_indices]
    hits = [int(expected) in row for expected, row in zip(y_test, top_classes)]
    return float(np.mean(hits)) if hits else 0.0


def anchor_check(
    model: RandomForestClassifier,
    anchors: pd.DataFrame,
    X_anchor: np.ndarray,
) -> list[dict]:
    anchor_pred = model.predict(X_anchor)
    anchor_probs = model.predict_proba(X_anchor)
    results = []

    for row, pred, probs in zip(anchors.to_dict("records"), anchor_pred, anchor_probs):
        pred_id = int(pred)
        expected_id = int(row["target_id"])
        results.append(
            {
                "name": row["anchor_name"],
                "expected_target_id": expected_id,
                "expected_target": TARGETS[expected_id],
                "predicted_target_id": pred_id,
                "predicted_target": TARGETS[pred_id],
                "confidence": float(np.max(probs)),
                "matched": pred_id == expected_id,
            }
        )

    return results


def class_counts_from_array(values: np.ndarray) -> dict[str, int]:
    counts = pd.Series(values).value_counts().sort_index()
    return {str(int(target_id)): int(count) for target_id, count in counts.items()}


def random_split_indices(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    indices = np.arange(len(y))
    train_indices, test_indices = train_test_split(
        indices,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    return np.asarray(train_indices), np.asarray(test_indices)


def stratified_scaffold_split(dataset: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
    rng = np.random.default_rng(RANDOM_STATE)
    split_df = dataset.copy()
    split_df["scaffold"] = split_df["canonical_smiles"].map(scaffold_smiles)
    train_indices: list[int] = []
    test_indices: list[int] = []
    notes: list[str] = []

    for target_id, group in split_df.groupby("target_id", sort=True):
        scaffold_groups = [
            (scaffold, list(scaffold_group.index))
            for scaffold, scaffold_group in group.groupby("scaffold", sort=False)
        ]

        if len(scaffold_groups) < 2 or len(group) < 3:
            row_indices = list(group.index)
            rng.shuffle(row_indices)
            test_count = max(1, int(round(len(row_indices) * TEST_SIZE)))
            test_indices.extend(row_indices[:test_count])
            train_indices.extend(row_indices[test_count:])
            notes.append(
                f"{TARGETS[int(target_id)]}: used row fallback for scaffold split "
                f"({len(scaffold_groups)} scaffold group)."
            )
            continue

        rng.shuffle(scaffold_groups)
        scaffold_groups = sorted(scaffold_groups, key=lambda item: len(item[1]))
        target_test_count = max(1, int(round(len(group) * TEST_SIZE)))
        class_test_indices: list[int] = []

        for _, indices in scaffold_groups:
            if not class_test_indices or len(class_test_indices) + len(indices) <= target_test_count:
                class_test_indices.extend(indices)
            if len(class_test_indices) >= target_test_count:
                break

        class_test_set = set(class_test_indices)
        class_train_indices = [int(index) for index in group.index if index not in class_test_set]
        if not class_train_indices:
            row_indices = list(group.index)
            rng.shuffle(row_indices)
            test_count = max(1, int(round(len(row_indices) * TEST_SIZE)))
            class_test_set = set(row_indices[:test_count])
            class_train_indices = [int(index) for index in row_indices[test_count:]]
            notes.append(f"{TARGETS[int(target_id)]}: scaffold split fallback kept train rows.")

        actual_fraction = len(class_test_set) / len(group)
        if actual_fraction > TEST_SIZE * 1.75:
            notes.append(
                f"{TARGETS[int(target_id)]}: scaffold test fraction is {actual_fraction:.1%} "
                "because one scaffold group is large."
            )

        test_indices.extend(sorted(class_test_set))
        train_indices.extend(class_train_indices)

    return np.asarray(train_indices), np.asarray(test_indices), notes


def evaluate_split(
    name: str,
    X: np.ndarray,
    y: np.ndarray,
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    X_anchor: np.ndarray,
    y_anchor: np.ndarray,
    anchor_repeat: int,
) -> dict:
    X_train = X[train_indices]
    y_train = y[train_indices]
    X_test = X[test_indices]
    y_test = y[test_indices]
    X_train_augmented, y_train_augmented = add_anchor_repeats(
        X_train,
        y_train,
        X_anchor,
        y_anchor,
        anchor_repeat,
    )

    model = build_model()
    model.fit(X_train_augmented, y_train_augmented)
    y_pred = model.predict(X_test)
    labels = sorted(TARGETS)

    return {
        "name": name,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred)),
        "macro_f1": float(f1_score(y_test, y_pred, labels=labels, average="macro", zero_division=0)),
        "top3_accuracy": top_k_accuracy(model, X_test, y_test, k=3),
        "classification_report": classification_report(
            y_test,
            y_pred,
            labels=labels,
            target_names=[TARGETS[i] for i in labels],
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=labels).tolist(),
        "train_rows": int(len(y_train)),
        "train_rows_with_anchor_repeats": int(len(y_train_augmented)),
        "test_rows": int(len(y_test)),
        "test_class_counts": class_counts_from_array(y_test),
        "oob_score": float(getattr(model, "oob_score_", np.nan)),
    }


def model_limitations(dataset: pd.DataFrame, anchor_repeat: int) -> list[str]:
    counts = dataset.groupby(["target_id", "target_name"]).size()
    rare_classes = counts[counts < MIN_CLASS_ROWS_WARNING]
    limitations = [
        (
            "This is a target-label classifier trained on active or selected molecules. "
            "It does not estimate potency and does not distinguish active compounds from inactive non-binders."
        ),
        (
            "Random holdout accuracy can be optimistic for close chemical analogues; "
            "the scaffold holdout is the stricter estimate for new scaffolds."
        ),
        (
            "Random Forest probabilities are tree-vote fractions, not calibrated clinical probabilities. "
            "Low-confidence predictions should be treated as exploratory."
        ),
        (
            "Cross-target ambiguous molecules are dropped, so true polypharmacology is underrepresented."
        ),
        "No external prospective validation set is available in this repository.",
    ]

    if len(rare_classes):
        rare_summary = ", ".join(
            f"{target_name}={int(count)}"
            for (_, target_name), count in rare_classes.items()
        )
        limitations.append(
            f"Rare classes have limited training support ({rare_summary}); predictions for these classes are less reliable."
        )

    if anchor_repeat > 0:
        limitations.append(
            "Curated benchmark anchors are included in training, so the anchor check is a fit sanity check, "
            "not an independent benchmark."
        )

    return limitations


def train_model(
    dataset: pd.DataFrame,
    anchors: pd.DataFrame,
    anchor_repeat: int = ANCHOR_REPEAT,
) -> tuple[RandomForestClassifier, dict]:
    X, _ = featurize(dataset["canonical_smiles"])
    y = dataset["target_id"].astype(int).to_numpy()
    X_anchor, _ = featurize(anchors["canonical_smiles"])
    y_anchor = anchors["target_id"].astype(int).to_numpy()

    random_train_indices, random_test_indices = random_split_indices(y)
    random_metrics = evaluate_split(
        "Random stratified holdout",
        X,
        y,
        random_train_indices,
        random_test_indices,
        X_anchor,
        y_anchor,
        anchor_repeat,
    )

    scaffold_train_indices, scaffold_test_indices, scaffold_notes = stratified_scaffold_split(dataset)
    scaffold_metrics = evaluate_split(
        "Per-class scaffold holdout",
        X,
        y,
        scaffold_train_indices,
        scaffold_test_indices,
        X_anchor,
        y_anchor,
        anchor_repeat,
    )

    X_final, y_final = add_anchor_repeats(X, y, X_anchor, y_anchor, anchor_repeat)
    final_model = build_model()
    final_model.fit(X_final, y_final)

    metrics = {
        "anchor_repeat": int(anchor_repeat),
        "random_holdout": random_metrics,
        "scaffold_holdout": scaffold_metrics,
        "scaffold_split_notes": scaffold_notes,
        "final_train_rows": int(len(y)),
        "final_train_rows_with_anchor_repeats": int(len(y_final)),
        "final_oob_score": float(getattr(final_model, "oob_score_", np.nan)),
        "anchor_results": anchor_check(final_model, anchors, X_anchor),
        "limitations": model_limitations(dataset, anchor_repeat),
    }

    return final_model, metrics


def write_report(
    dataset: pd.DataFrame,
    anchors: pd.DataFrame,
    metrics: dict,
    notes: list[str],
    output_path: Path,
) -> None:
    counts = dataset.groupby(["target_id", "target_name"]).size().reset_index(name="rows")
    source_counts = (
        dataset.groupby(["target_id", "target_name", "source"]).size().reset_index(name="rows")
    )
    random_metrics = metrics["random_holdout"]
    scaffold_metrics = metrics["scaffold_holdout"]
    labels_text = "Confusion matrix labels: " + ", ".join(
        f"{i}:{TARGETS[i]}" for i in sorted(TARGETS)
    )

    def evaluation_lines(title: str, section_metrics: dict) -> list[str]:
        return [
            title,
            "-" * len(title),
            (
                f"Rows: train={section_metrics['train_rows']} "
                f"test={section_metrics['test_rows']} "
                f"fit_rows_with_anchor_repeats={section_metrics['train_rows_with_anchor_repeats']}"
            ),
            f"Accuracy: {section_metrics['accuracy']:.4f}",
            f"Balanced accuracy: {section_metrics['balanced_accuracy']:.4f}",
            f"Macro F1: {section_metrics['macro_f1']:.4f}",
            f"Top-3 accuracy: {section_metrics['top3_accuracy']:.4f}",
            f"OOB score from split fit: {section_metrics['oob_score']:.4f}",
            "",
            section_metrics["classification_report"],
            "",
            labels_text,
            str(section_metrics["confusion_matrix"]),
            "",
        ]

    lines = [
        "Parkinson's Multiclass Random Forest Training Report",
        "=" * 58,
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "Model",
        "-----",
        "Estimator: sklearn.ensemble.RandomForestClassifier",
        "Trees: 500",
        "Class weighting: balanced_subsample",
        "OOB scoring: enabled",
        f"Feature space: {FINGERPRINT_SIZE + len(ADMET_COLUMNS)} inputs",
        f"Features: {FINGERPRINT_SIZE} Morgan fingerprint bits + {len(ADMET_COLUMNS)} ADMET descriptors",
        (
            f"Benchmark anchors: {len(anchors)} molecules repeated "
            f"{metrics['anchor_repeat']}x in validation folds and final runtime fit"
            if metrics["anchor_repeat"] > 0
            else f"Benchmark anchors: {len(anchors)} molecules evaluated separately; not used for fitting"
        ),
        "Saved runtime artifact: refit on all eligible molecules after validation",
        "",
        "Dataset",
        "-------",
        f"Total deduplicated/capped molecules: {len(dataset)}",
        "",
        counts.to_string(index=False),
        "",
        "Validation Summary",
        "------------------",
        f"Random holdout accuracy: {random_metrics['accuracy']:.4f}",
        f"Random holdout balanced accuracy: {random_metrics['balanced_accuracy']:.4f}",
        f"Random holdout macro F1: {random_metrics['macro_f1']:.4f}",
        f"Scaffold holdout accuracy: {scaffold_metrics['accuracy']:.4f}",
        f"Scaffold holdout balanced accuracy: {scaffold_metrics['balanced_accuracy']:.4f}",
        f"Scaffold holdout macro F1: {scaffold_metrics['macro_f1']:.4f}",
        f"Final runtime fit rows: {metrics['final_train_rows']}",
        f"Final runtime fit rows with anchor repeats: {metrics['final_train_rows_with_anchor_repeats']}",
        f"Final runtime OOB score: {metrics['final_oob_score']:.4f}",
        "",
    ]

    lines.extend(evaluation_lines("Random Stratified Holdout", random_metrics))
    lines.extend(evaluation_lines("Per-Class Scaffold Holdout", scaffold_metrics))
    lines.extend(
        [
            "Benchmark Anchor Check",
            "----------------------",
        ]
    )

    for result in metrics["anchor_results"]:
        status = "PASS" if result["matched"] else "FAIL"
        lines.append(
            f"{status} {result['name']}: expected {result['expected_target']}, "
            f"predicted {result['predicted_target']} ({result['confidence']:.1%})"
        )

    lines.extend(
        [
            "",
            "Known Drawbacks / Remaining Limitations",
            "---------------------------------------",
        ]
    )
    lines.extend(f"- {limitation}" for limitation in metrics["limitations"])
    lines.extend(
        [
            "",
            "Source Counts",
            "-------------",
            source_counts.to_string(index=False),
            "",
            "Notes",
            "-----",
        ]
    )
    lines.extend(notes or ["None"])
    if metrics["scaffold_split_notes"]:
        lines.extend(["", "Scaffold split notes:"])
        lines.extend(f"- {note}" for note in metrics["scaffold_split_notes"])
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Parkinson's multiclass runtime model.")
    parser.add_argument("--replace", action="store_true", help="Replace models/parkinsons_rf_model.pkl.")
    parser.add_argument(
        "--anchor-repeat",
        type=int,
        default=ANCHOR_REPEAT,
        help="Repeat each curated benchmark anchor this many times in validation folds and final fit.",
    )
    args = parser.parse_args()
    if args.anchor_repeat < 0:
        raise ValueError("--anchor-repeat must be zero or greater.")

    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    dataset, notes = load_training_records()
    anchors = load_anchor_records()
    model, metrics = train_model(dataset, anchors, anchor_repeat=args.anchor_repeat)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    trained_model_path = MODEL_DIR / "parkinsons_rf_model_2056.pkl"
    metadata_path = MODEL_DIR / "parkinsons_rf_model_metadata.json"
    report_path = REPORT_DIR / "multiclass_2056_training_report.txt"

    joblib.dump(model, trained_model_path)

    class_counts = {
        str(int(target_id)): int(count)
        for target_id, count in dataset.groupby("target_id").size().items()
    }
    rare_classes = {
        str(target_id): TARGETS[int(target_id)]
        for target_id, count in class_counts.items()
        if count < MIN_CLASS_ROWS_WARNING
    }
    random_metrics = metrics["random_holdout"]
    scaffold_metrics = metrics["scaffold_holdout"]
    metadata = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "model_file": "parkinsons_rf_model.pkl" if args.replace else trained_model_path.name,
        "training_script": "scripts/train_multiclass_model.py",
        "feature_count": FINGERPRINT_SIZE + len(ADMET_COLUMNS),
        "fingerprint_size": FINGERPRINT_SIZE,
        "admet_columns": ADMET_COLUMNS,
        "classes": {str(k): v for k, v in TARGETS.items()},
        "class_counts": class_counts,
        "total_rows": int(len(dataset)),
        "holdout_accuracy": random_metrics["accuracy"],
        "random_holdout_accuracy": random_metrics["accuracy"],
        "random_holdout_balanced_accuracy": random_metrics["balanced_accuracy"],
        "random_holdout_macro_f1": random_metrics["macro_f1"],
        "random_holdout_top3_accuracy": random_metrics["top3_accuracy"],
        "random_holdout_oob_score": random_metrics["oob_score"],
        "scaffold_holdout_accuracy": scaffold_metrics["accuracy"],
        "scaffold_holdout_balanced_accuracy": scaffold_metrics["balanced_accuracy"],
        "scaffold_holdout_macro_f1": scaffold_metrics["macro_f1"],
        "scaffold_holdout_top3_accuracy": scaffold_metrics["top3_accuracy"],
        "scaffold_holdout_oob_score": scaffold_metrics["oob_score"],
        "final_oob_score": metrics["final_oob_score"],
        "train_rows": random_metrics["train_rows"],
        "train_rows_with_anchor_repeats": random_metrics["train_rows_with_anchor_repeats"],
        "test_rows": random_metrics["test_rows"],
        "final_train_rows": metrics["final_train_rows"],
        "final_train_rows_with_anchor_repeats": metrics["final_train_rows_with_anchor_repeats"],
        "anchor_repeat": metrics["anchor_repeat"],
        "anchor_results": metrics["anchor_results"],
        "rare_class_threshold": MIN_CLASS_ROWS_WARNING,
        "rare_classes": rare_classes,
        "limitations": metrics["limitations"],
        "scaffold_split_notes": metrics["scaffold_split_notes"],
        "notes": notes,
    }

    write_report(dataset, anchors, metrics, notes, report_path)

    if args.replace:
        runtime_model_path = MODEL_DIR / "parkinsons_rf_model.pkl"
        if runtime_model_path.exists():
            backup_path = MODEL_DIR / f"parkinsons_rf_model_previous_backup_{timestamp}.pkl"
            shutil.copy2(runtime_model_path, backup_path)
            metadata["previous_model_backup"] = backup_path.name
        shutil.copy2(trained_model_path, runtime_model_path)

    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Dataset rows: {len(dataset)}")
    print("Class counts:")
    for target_id, count in sorted(class_counts.items(), key=lambda item: int(item[0])):
        print(f"  {target_id} {TARGETS[int(target_id)]:<10} {count}")
    print(f"Random holdout accuracy: {random_metrics['accuracy']:.4f}")
    print(f"Random holdout macro F1: {random_metrics['macro_f1']:.4f}")
    print(f"Scaffold holdout accuracy: {scaffold_metrics['accuracy']:.4f}")
    print(f"Scaffold holdout macro F1: {scaffold_metrics['macro_f1']:.4f}")
    print(f"Final runtime OOB score: {metrics['final_oob_score']:.4f}")
    print("Benchmark anchors:")
    for result in metrics["anchor_results"]:
        status = "PASS" if result["matched"] else "FAIL"
        print(
            f"  {status} {result['name']}: {result['predicted_target']} "
            f"({result['confidence']:.1%})"
        )
    print(f"Model written: {trained_model_path}")
    if args.replace:
        print("Runtime model replaced: models/parkinsons_rf_model.pkl")
    print(f"Metadata written: {metadata_path}")
    print(f"Report written: {report_path}")


if __name__ == "__main__":
    main()
