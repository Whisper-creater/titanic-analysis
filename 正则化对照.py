import numpy as np
from sklearn.linear_model import Lasso, LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold

from 特征筛选 import feature_groups, load_experiment, metrics, prepare_fold


LASSO_ALPHAS = [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1]
RIDGE_ALPHAS = [0.001, 0.01, 0.1, 1, 10, 100, 1000]
LOGISTIC_CS = [0.001, 0.01, 0.1, 1, 10, 100, 1000]


def score(factory, strength, fold, logistic):
    fit, val, y_fit, y_val = fold
    model = factory(strength).fit(fit, y_fit)
    prediction = model.predict_proba(val)[:, 1] if logistic else model.predict(val)
    return metrics(y_val, prediction)


def main():
    data, _, _, folds = load_experiment()
    group = "称谓 + 家庭人数"
    features = feature_groups(data)[group]
    y = data.Survived

    def prepare(train, validation):
        fit, val = prepare_fold(data, features, group, train, validation)
        return fit, val, y.loc[train], y.loc[validation]

    cases = [
        ("线性回归 L1", lambda a: Lasso(alpha=a, max_iter=30000), LASSO_ALPHAS, False),
        ("线性回归 L2", lambda a: Ridge(alpha=a), RIDGE_ALPHAS, False),
        (
            "逻辑回归 L1",
            lambda c: LogisticRegression(
                C=c, l1_ratio=1, solver="saga", max_iter=20000, random_state=30
            ),
            LOGISTIC_CS,
            True,
        ),
        (
            "逻辑回归 L2",
            lambda c: LogisticRegression(C=c, l1_ratio=0, solver="lbfgs", max_iter=2000),
            LOGISTIC_CS,
            True,
        ),
    ]
    results = {name: [] for name, *_ in cases}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=30)
    for train, validation in folds:
        inner = [prepare(train[a], train[b]) for a, b in cv.split(train, y.loc[train])]
        outer = prepare(train, validation)
        for name, factory, grid, logistic in cases:
            inner_scores = {
                strength: tuple(np.mean(
                    [score(factory, strength, fold, logistic) for fold in inner], axis=0
                ))
                for strength in grid
            }
            best = max(inner_scores, key=inner_scores.__getitem__)
            results[name].append((best, *score(factory, best, outer, logistic)))

    print("模型 | 各外层折选中的参数 | 5 折平均准确率 | 生还者 F1")
    for name, rows in results.items():
        accuracy, f1 = np.mean(rows, axis=0)[1:]
        parameters = [row[0] for row in rows]
        print(f"{name} | {parameters} | {accuracy:.2%} | {f1:.4f}")


if __name__ == "__main__":
    main()
