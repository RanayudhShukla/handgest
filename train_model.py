import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

print("Loading dataset...")

data, labels = pickle.load(open("gesture_data.pkl", "rb"))

X = np.array(data)
y = np.array(labels)

print("Label distribution:", Counter(y))

if len(set(y)) < 2:
    print(" ERROR: Only one gesture in dataset — collect more!")
    exit()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(
    n_estimators=800,
    max_depth=30,
    class_weight="balanced",
    random_state=42
)

model.fit(X_train, y_train)

acc = accuracy_score(y_test, model.predict(X_test))
print("Validation Accuracy:", acc)

pickle.dump(model, open("gesture_model.pkl", "wb"))

print(" Model trained successfully")
