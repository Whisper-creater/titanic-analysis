import argparse

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from 特征筛选 import feature_groups, load_experiment, metrics, prepare_fold


def report(name, scores):
    accuracy, f1 = np.mean(scores, axis=0)
    print(f"{name} | {accuracy:.2%} | {f1:.4f}", flush=True)


def fixed_scores(features, y, folds):
    scores = []
    for train, val in folds:
        model = make_pipeline(
            SimpleImputer(), MinMaxScaler(),
            KNeighborsClassifier(n_neighbors=13, metric="manhattan", weights="distance"),
        )
        model.fit(features.loc[train], y.loc[train])
        scores.append(metrics(y.loc[val], model.predict(features.loc[val])))
    return np.asarray(scores)


def search(features, y, train, pipeline, scale_parameter, neighbors, jobs):
    grid = {
        scale_parameter: [StandardScaler(), MinMaxScaler()],
        "knn__metric": ["euclidean", "manhattan"],
        "knn__n_neighbors": list(neighbors),
        "knn__weights": ["uniform", "distance"],
    }
    cv = StratifiedKFold(5, shuffle=True, random_state=30)
    estimator = GridSearchCV(
        pipeline, grid, cv=cv, scoring={"accuracy": "accuracy", "f1": "f1"},
        refit="accuracy", n_jobs=jobs, error_score="raise",
    )
    return estimator.fit(features.loc[train], y.loc[train])


def nested_scores(features, y, folds, pipeline, scale_parameter, neighbors, jobs):
    scores = []
    for train, val in folds:
        estimator = search(features, y, train, pipeline, scale_parameter, neighbors, jobs)
        scores.append(metrics(y.loc[val], estimator.predict(features.loc[val])))
    return scores


def run_grid(data, features, group, train, folds, jobs):
    y = data.Survived
    baseline = []
    for fit_indices, val_indices in folds:
        fit, val = prepare_fold(data, features, group, fit_indices, val_indices)
        model = KNeighborsClassifier(n_neighbors=5, metric="euclidean", weights="uniform")
        model.fit(fit, y.loc[fit_indices])
        baseline.append(metrics(y.loc[val_indices], model.predict_proba(val)[:, 1]))
    report("KNN 基线", baseline)

    pipeline = Pipeline([
        ("impute", SimpleImputer()),
        ("scale", StandardScaler()),
        ("knn", KNeighborsClassifier()),
    ])
    neighbors = range(1, 32, 2)
    report("五特征嵌套网格", nested_scores(features, y, folds, pipeline, "scale", neighbors, jobs))
    estimator = search(features, y, train, pipeline, "scale", neighbors, jobs)
    f1 = estimator.cv_results_["mean_test_f1"][estimator.best_index_]
    print(f"全训练集选参 | {estimator.best_params_} | {estimator.best_score_:.2%} | {f1:.4f}")


def run_encoding(features, y, classes, folds, jobs):
    encoded = features.drop(columns="Pclass").join(classes)
    for name, x, numeric in [
        ("数字舱位", features, ["Pclass", "Age", "FamilySize"]),
        ("独热舱位", encoded, ["Age", "FamilySize"]),
    ]:
        for scope, columns in [("全部列", list(x.columns)), ("仅数值列", numeric)]:
            prep = ColumnTransformer([
                ("scale", make_pipeline(SimpleImputer(), StandardScaler()), columns),
            ], remainder="passthrough")
            pipeline = Pipeline([("prep", prep), ("knn", KNeighborsClassifier())])
            scores = nested_scores(
                x, y, folds, pipeline, "prep__scale__standardscaler", range(7, 18), jobs,
            )
            report(f"{name} + {scope}", scores)


def run_features(groups, y, classes, folds):
    family_group = groups["家庭人数分组"].filter(like="FamilyGroup")
    candidates = {
        "基线": groups["基线"],
        "加称谓": groups["称谓"],
        "加家庭人数": groups["家庭人数"],
        "加称谓和家庭人数": groups["称谓 + 家庭人数"],
        "加称谓和家庭人数分组": groups["称谓"].join(family_group),
    }
    results = {
        name: fixed_scores(x.drop(columns="Pclass").join(classes), y, folds)
        for name, x in candidates.items()
    }
    for name, scores in results.items():
        report(name, scores)
        delta = scores[:, 0] - results["基线"][:, 0]
        print(f"  对基线胜/平/负 | {sum(delta > 0)}/{sum(delta == 0)}/{sum(delta < 0)}")


def main():
    parser = argparse.ArgumentParser(description="复现泰坦尼克号 KNN 对照实验")
    parser.add_argument("experiment", nargs="?", default="all",
                        choices=["all", "grid", "encoding", "features"])
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()

    data, train, _, folds = load_experiment()
    groups = feature_groups(data)
    group = "称谓 + 家庭人数"
    features = groups[group]
    classes = pd.get_dummies(data.Pclass, prefix="Class")
    if args.experiment in ("all", "grid"):
        run_grid(data, features, group, train, folds, args.jobs)
    if args.experiment in ("all", "encoding"):
        run_encoding(features, data.Survived, classes, folds, args.jobs)
    if args.experiment in ("all", "features"):
        run_features(groups, data.Survived, classes, folds)


if __name__ == "__main__":
    main()
