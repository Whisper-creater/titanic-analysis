import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import classification_report
from sklearn.metrics import mean_squared_error, root_mean_squared_error, mean_absolute_error
from sklearn.metrics import accuracy_score

titanic_df = pd.read_csv('./data/train.csv')

x=titanic_df[['Pclass','Sex','Age']]
y=titanic_df['Survived']

x=x.copy()
x = pd.get_dummies(x)


x_train, x_test, y_train, y_test = train_test_split(x,y, test_size=0.2, random_state=30)
transfer = StandardScaler()
age_mean = x_train['Age'].mean()
x_train['Age'] = x_train['Age'].fillna(age_mean)
x_test['Age'] = x_test['Age'].fillna(age_mean)

x_train = transfer.fit_transform(x_train)
x_test = transfer.transform(x_test)

estimator = LinearRegression(fit_intercept=True)

estimator.fit(x_train, y_train)

y_predict = estimator.predict(x_test)
y_class = (y_predict >= 0.5).astype(int)

print("准确率", accuracy_score(y_test, y_class))
print(classification_report(
    y_test, y_class, labels=[0, 1], target_names=["Died", "Survived"]
))