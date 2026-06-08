import pandas as pd
from sklearn.linear_model import LinearRegression

data = pd.read_csv("sample_data.csv")

X = data[["Area"]]
y = data["Price"]

model = LinearRegression()
model.fit(X, y)

prediction = model.predict([[1700]])

print("Predicted Price:", prediction[0])