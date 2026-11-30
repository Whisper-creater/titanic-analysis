import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression

from 特征筛选 import feature_groups, load_experiment, metrics, prepare_fold


def main():
    data, _, _, folds = load_experiment()
    group = "称谓 + 家庭人数"
    features = feature_groups(data)[group]
    scores = {"普通线性回归": [], "逻辑回归（无正则化）": []}

    print("折 | 模型 | 准确率 | 生还者 F1")
    for fold, (train, validation) in enumerate(folds, start=1):
        fit, val = prepare_fold(data, features, group, train, validation)
        y_train = data.Survived.loc[train]
        y_val = data.Survived.loc[validation]
        linear = LinearRegression().fit(fit, y_train)
        logistic = LogisticRegression(C=np.inf, solver="lbfgs", max_iter=2000).fit(fit, y_train)
        predictions = [linear.predict(val), logistic.predict_proba(val)[:, 1]]
        for name, values in zip(scores, predictions):
            accuracy, f1 = metrics(y_val, values)
            scores[name].append((accuracy, f1))
            print(f"{fold} | {name} | {accuracy:.2%} | {f1:.4f}")

    for name, fold_scores in scores.items():
        accuracy, f1 = np.mean(fold_scores, axis=0)
        print(f"5 折平均 | {name} | {accuracy:.2%} | {f1:.4f}")


if __name__ == "__main__":
    main()
