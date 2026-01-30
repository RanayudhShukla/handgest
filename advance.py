import cv2
import mediapipe as mp
import time
import pyautogui
import numpy as np
import pickle
import os
import sys
from collections import deque

pyautogui.FAILSAFE = False

MODEL_PATH = "gesture_model.pkl"

if not os.path.exists(MODEL_PATH):
    print("Model file not found.")
    sys.exit()

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
    max_num_hands=1
)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Camera not detected.")
    sys.exit()

last_action_time = 0
cooldown = 0.35
history = deque(maxlen=7)

last_confirmed_gesture = None
confirm_threshold = 5

LABELS = {
    0: "Pause",
    1: "Play",
    2: "Next",
    3: "Previous",
    4: "Volume Up",
    5: "Volume Down"
}

COLORS = {
    0: (0, 255, 255),
    1: (0, 255, 0),
    2: (255, 0, 0),
    3: (255, 100, 0),
    4: (0, 0, 255),
    5: (255, 0, 255)
}

def extract_landmarks(hand_landmarks):
    points = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark])
    base = points[0]
    points = points - base
    scale = np.linalg.norm(points)
    if scale > 0:
        points = points / scale
    return points.flatten().reshape(1, -1)

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    prediction = None
    confidence = 0

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            features = extract_landmarks(hand_landmarks)

            probs = model.predict_proba(features)[0]
            confidence = max(probs)
            predicted_label = np.argmax(probs)

            if confidence > 0.45:
                history.append(predicted_label)

            if len(history) == history.maxlen:
                most_common = max(set(history), key=history.count)
                if history.count(most_common) >= confirm_threshold:
                    prediction = most_common

    label_text = "No Gesture"
    color = (200, 200, 200)

    if prediction is not None:
        label_text = f"{LABELS[prediction]} ({confidence:.2f})"
        color = COLORS[prediction]

    cv2.putText(frame, label_text, (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)

    current_time = time.time()

    if prediction is not None and current_time - last_action_time > cooldown:

        # Volume spam allowed
        if prediction in [4, 5]:

            if prediction == 4:
                pyautogui.press("up")

            elif prediction == 5:
                pyautogui.press("down")

            last_action_time = current_time

        # Other controls spam blocked
        else:
            if prediction != last_confirmed_gesture:

                if prediction == 1:
                    pyautogui.press("space")

                elif prediction == 0:
                    pyautogui.press("space")

                elif prediction == 2:
                    pyautogui.hotkey("shift", "n")

                elif prediction == 3:
                    pyautogui.hotkey("shift", "p")

                with open("security.log", "a", encoding="utf-8") as log:
                    log.write(f"{time.ctime()} -> {LABELS[prediction]}\n")

                last_confirmed_gesture = prediction
                last_action_time = current_time

    cv2.imshow("Gesture Controller", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
