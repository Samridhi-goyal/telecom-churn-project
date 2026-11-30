import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score
)


def tune_threshold(
    pipeline,
    X_train,
    y_train
):

    print("\n" + "=" * 50)
    print("THRESHOLD TUNING")
    print("=" * 50)

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    probabilities = np.zeros(
        len(y_train)
    )

    for train_index, val_index in cv.split(
        X_train,
        y_train
    ):

        model = clone(pipeline)

        X_fold_train = X_train.iloc[
            train_index
        ]

        X_fold_val = X_train.iloc[
            val_index
        ]

        y_fold_train = y_train.iloc[
            train_index
        ]

        model.fit(
            X_fold_train,
            y_fold_train
        )

        probabilities[val_index] = (
            model.predict_proba(
                X_fold_val
            )[:, 1]
        )

    thresholds = np.arange(
        0.30,
        0.71,
        0.02
    )

    results = []

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        precision = precision_score(
            y_train,
            predictions
        )

        recall = recall_score(
            y_train,
            predictions
        )

        f1 = f1_score(
            y_train,
            predictions
        )

        results.append({
            "Threshold": threshold,
            "Precision": precision,
            "Recall": recall,
            "F1": f1
        })

    results_df = pd.DataFrame(
        results
    )

    best_row = results_df.loc[
        results_df["F1"].idxmax()
    ]

    best_threshold = best_row[
        "Threshold"
    ]

    print("\nThreshold Results:")

    print(
        results_df
        .round(4)
        .to_string(index=False)
    )

    print(
        "\nBest Threshold:",
        round(
            best_threshold,
            2
        )
    )

    print(
        "Precision:",
        round(
            best_row["Precision"],
            4
        )
    )

    print(
        "Recall:",
        round(
            best_row["Recall"],
            4
        )
    )

    print(
        "F1:",
        round(
            best_row["F1"],
            4
        )
    )

    return (
        best_threshold,
        results_df
    )