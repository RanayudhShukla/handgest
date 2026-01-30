import cv2
import mediapipe as mp
import numpy as np
import pickle
import os
from collections import Counter

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

GESTURES = {
    0: "Pause",
    1: "Play",
    2: "Next Song",
    3: "Previous Song",
    4: "Volume Up",
    5: "Volume Down"
}

print("\nGesture Labels:")
for k, v in GESTURES.items():
    print(k, "=", v)

label = int(input("\nEnter label (0–5): "))
print("Hold hand steady — Press S to save | Q to quit")

cap = cv2.VideoCapture(0)
data, labels = [], []

old_data, old_labels = [], []

if os.path.exists("gesture_data.pkl"):
    try:
        with open("gesture_data.pkl", "rb") as f:
            old_data, old_labels = pickle.load(f)
    except:
        print("⚠ Old dataset corrupted — starting fresh")

label_counter = Counter(old_labels)

def extract_landmarks(hand_landmarks):
    points = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark])
    base = points[0]
    points = points - base
    scale = np.linalg.norm(points)
    if scale > 0:
        points = points / scale
    return points.flatten().tolist()

print("\n Current Saved Samples:", label_counter)

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            features = extract_landmarks(hand_landmarks)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("s"):
                data.append(features)
                labels.append(label)
                label_counter[label] += 1

                print(f" Saved {GESTURES[label]} | Label Count: {label_counter[label]} | Total: {sum(label_counter.values())}")

    cv2.imshow("Collect Data", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

old_data.extend(data)
old_labels.extend(labels)

with open("gesture_data.pkl", "wb") as f:
    pickle.dump((old_data, old_labels), f)

print("\n Data appended successfully!")
print("FINAL COUNTS:", Counter(old_labels))
