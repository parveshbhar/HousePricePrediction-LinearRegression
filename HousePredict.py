import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

df = pd.read_csv("HousePricePrediction.csv")
df = df.dropna(subset=["SalePrice"])

X = df.drop("SalePrice", axis=1)
y = df["SalePrice"]

# One Hot Encoding

X = pd.get_dummies(
    X,
    drop_first=True,
    dtype=int
)

X_train, X_test, y_train, y_test = train_test_split( X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
print("R2 Score:", r2)
print("MAE:", mae)