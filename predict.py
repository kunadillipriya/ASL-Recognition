"""
Sign Language Recognition — Live Webcam Inference (DEBUG VERSION)
---------------------------------------------------------------------
Same as predict_live.py but:
  - Always shows the top prediction (no hiding behind a threshold)
  - Prints top-3 predictions with confidence, so you can see what's
    going on if accuracy looks off
  - Lets you visually confirm the ROI crop that's actually being fed
    to the model (a small preview window)

Usage:
    python predict_live_debug.py --model sign_model.keras --labels class_names.json
"""

import argparse
import json
import cv2
import numpy as np
import tensorflow as tf

IMG_SIZE = 128
ROI = (150, 100, 450, 400)  # x1, y1, x2, y2


def preprocess(frame_roi):
    img = cv2.cvtColor(frame_roi, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img.astype("float32") / 255.0
    return np.expand_dims(img, axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="sign_model.keras")
    parser.add_argument("--labels", type=str, default="class_names.json")
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    model = tf.keras.models.load_model(args.model)
    with open(args.labels) as f:
        class_names = json.load(f)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    x1, y1, x2, y2 = ROI

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        roi = frame[y1:y2, x1:x2]

        input_tensor = preprocess(roi)
        preds = model.predict(input_tensor, verbose=0)[0]

        top3_idx = np.argsort(preds)[-3:][::-1]
        top3 = [(class_names[i], preds[i]) for i in top3_idx]

        # Always show the #1 guess, no threshold
        label, conf = top3[0]
        text = f"{label} ({conf*100:.1f}%)"

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, text, (x1, y1 - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 3)

        # Print full top-3 to console every frame
        print(" | ".join(f"{l}:{c*100:.1f}%" for l, c in top3))

        # Show exactly what the model sees
        preview = cv2.resize(roi, (200, 200))
        cv2.imshow("Model Input (what the CNN actually sees)", preview)
        cv2.imshow("Sign Language Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()