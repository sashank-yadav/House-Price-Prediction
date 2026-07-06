import joblib

model = joblib.load("models/model.pkl")

sample = [[
    8.3,
    40,
    6,
    1,
    300,
    3,
    37.8,
    -122.2
]]

prediction = model.predict(sample)

print("Predicted House Value:", prediction[0])