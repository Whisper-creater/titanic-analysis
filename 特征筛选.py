from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler


def load_experiment():
    data = pd.read_csv(Path(__file__).resolve().parent / "data" / "train.csv")
    train, holdout = train_test_split(data.index.to_numpy(), test_size=0.2, random_state=30)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=30)
    folds = [(train[a], train[b]) for a, b in cv.split(train, data.Survived.loc[train])]
    return data, train, holdout, folds


def feature_groups(data):
    base = pd.get_dummies(data[["Pclass", "Sex", "Age"]])
    family = data.SibSp + data.Parch + 1
    title = data.Name.str.extract(r",\s*([^.]*)\.", expand=False)
    title = title.replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
    title = title.where(title.isin(["Mr", "Mrs", "Miss", "Master"]), "Rare")
    titles = base.join(pd.get_dummies(title, prefix="Title"))
    classes = pd.get_dummies(data.Pclass, prefix="Class")
    encoded = base.drop(columns="Pclass").join(classes)
    interaction = classes.mul(data.Sex.eq("female"), axis=0).add_prefix("Female_")
    return {
        "基线": base,
        "家庭人数": base.assign(FamilySize=family),
        "是否独行": base.assign(Alone=family.eq(1)),
        "家庭人数分组": base.join(pd.get_dummies(pd.cut(family, [0, 1, 4, np.inf]), prefix="FamilyGroup")),
        "SibSp": base.assign(SibSp=data.SibSp),
        "Parch": base.assign(Parch=data.Parch),
        "称谓": titles,
        "年龄分段": base,
        "儿童标记": base,
        "原始票价": base.assign(Fare=data.Fare),
        "对数票价": base.assign(LogFare=np.log1p(data.Fare)),
        "同票人数": base,
        "是否有舱房记录": base.assign(HasCabin=data.Cabin.notna()),
        "甲板字母": base.join(pd.get_dummies(data.Cabin.str[0].fillna("Unknown"), prefix="Deck")),
        "登船港口": base.join(pd.get_dummies(data.Embarked.fillna("Unknown"), prefix="Embarked")),
        "舱位改为独热编码": encoded,
        "舱位独热编码 + 性别与舱位交互": encoded.join(interaction),
        "称谓 + 家庭人数": titles.assign(FamilySize=family),
    }


def prepare_fold(data, features, group, train, validation):
    fit = features.loc[train].copy()
    val = features.loc[validation].copy()
    age_mean = fit.Age.mean()
    for part in (fit, val):
        part["Age"] = part.Age.fillna(age_mean)
        if group == "年龄分段":
            edges = [-1, 16, 32, 48, 64, np.inf]
            for low, high in zip(edges, edges[1:]):
                part[f"AgeBand_{low}"] = (part.Age > low) & (part.Age <= high)
        if group == "儿童标记":
            part["Child"] = part.Age <= 16
    if group == "同票人数":
        counts = data.Ticket.loc[train].value_counts()
        fit["TicketCount"] = data.Ticket.loc[train].map(counts)
        val["TicketCount"] = data.Ticket.loc[validation].map(counts).fillna(0) + 1
    scaler = StandardScaler()
    return scaler.fit_transform(fit), scaler.transform(val)


def metrics(actual, scores):
    predicted = scores >= 0.5
    return accuracy_score(actual, predicted), f1_score(actual, predicted)


def score_linear(data, features, group, train, validation):
    fit, val = prepare_fold(data, features, group, train, validation)
    model = LinearRegression().fit(fit, data.Survived.loc[train])
    return metrics(data.Survived.loc[validation], model.predict(val))


def main():
    data, train, holdout, folds = load_experiment()
    groups = feature_groups(data)
    results = {}
    for group, features in groups.items():
        scores = [score_linear(data, features, group, a, b) for a, b in folds]
        results[group] = np.mean(scores, axis=0)

    print("特征组 | 5 折平均准确率 | 相对基线（百分点） | 生还者 F1")
    for group, (accuracy, f1) in results.items():
        delta = (accuracy - results["基线"][0]) * 100
        print(f"{group} | {accuracy:.2%} | {delta:+.2f} | {f1:.4f}")

    winner = max(results, key=lambda group: tuple(results[group]))
    accuracy, f1 = score_linear(data, groups[winner], winner, train, holdout)
    print(f"留出集（{len(holdout)} 条） | {winner} | {accuracy:.2%} | {f1:.4f}")


if __name__ == "__main__":
    main()
