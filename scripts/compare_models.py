"""Compare CNN+YOLO vs CNN-RNN+YOLO on a labeled image folder.

Usage (PowerShell):
    python scripts\compare_models.py --test_dir train/data --yolo model\yolo_model.pt --cnn model\CNN_model.h5 --cnn_rnn model\CNN_RNN_model.h5

Test directory should have subfolders for each class (e.g., Closed, Open, yawn, no_yawn).

Outputs a classification report and confusion matrix for both models and prints average inference times.
"""

import argparse
import os
import time
from collections import Counter

import cv2
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow import keras
from ultralytics import YOLO


def load_models(yolo_path, cnn_path, cnn_rnn_path):
    yolo = YOLO(yolo_path)
    cnn = keras.models.load_model(cnn_path)
    cnn_rnn = keras.models.load_model(cnn_rnn_path)
    return yolo, cnn, cnn_rnn


def crop_image(frame, bbox):
    bbox = bbox.astype(int)
    x1, y1, x2, y2 = bbox
    h, w = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w - 1, x2), min(h - 1, y2)
    return frame[y1:y2, x1:x2]


def process_eye_frame(eye_frame):
    processed = cv2.resize(eye_frame, (145, 145))
    processed = processed.astype("float") / 255.0
    processed = np.expand_dims(processed, axis=0)
    return processed


def predict_with_model(clf, eye_crops):
    """Predict label indices for given eye crops using the provided classifier.
    Returns the predicted class index by majority voting (or first if single).
    """
    preds = []
    for crop in eye_crops:
        if crop.size == 0:
            continue
        inp = process_eye_frame(crop)
        p = clf.predict(inp, verbose=0)
        preds.append(int(np.argmax(p)))
    if not preds:
        return None
    # majority vote
    most_common = Counter(preds).most_common(1)[0][0]
    return most_common


def extract_eyes_from_yolo(yolo_model, frame, conf=0.45):
    results = yolo_model.predict(frame, conf=conf, verbose=False)
    boxes_xyxy = results[0].boxes.xyxy.cpu().numpy()
    classes = results[0].boxes.cls.cpu().numpy().astype(int).tolist()

    boxes_heads = []
    boxes_eyes = []
    for box, cls in zip(boxes_xyxy, classes):
        if cls == 1:
            boxes_heads.append(box)
        else:
            boxes_eyes.append(box)

    if not boxes_heads:
        # fallback: consider whole frame
        head_box = np.array([0, 0, frame.shape[1] - 1, frame.shape[0] - 1])
    else:
        # pick largest head
        areas = [ (b[2]-b[0])*(b[3]-b[1]) for b in boxes_heads ]
        head_box = boxes_heads[int(np.argmax(areas))]

    eyes_in_head = []
    for b in boxes_eyes:
        if (b[0] >= head_box[0] and b[2] <= head_box[2] and b[1] >= head_box[1] and b[3] <= head_box[3]):
            eyes_in_head.append(b)

    # crop eye images
    crops = [crop_image(frame, b) for b in eyes_in_head]
    return crops


def walk_dataset(test_dir):
    items = []
    for label in sorted(os.listdir(test_dir)):
        label_dir = os.path.join(test_dir, label)
        if not os.path.isdir(label_dir):
            continue
        for fname in sorted(os.listdir(label_dir)):
            if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                items.append((os.path.join(label_dir, fname), label))
    return items


def evaluate(yolo, cnn, cnn_rnn, dataset_items, conf=0.45):
    gt = []
    pred_cnn = []
    pred_cnn_rnn = []

    times_cnn = []
    times_cnn_rnn = []

    for path, label in dataset_items:
        img = cv2.imread(path)
        if img is None:
            continue

        # extract eye crops using YOLO
        eye_crops = extract_eyes_from_yolo(yolo, img, conf=conf)

        # CNN
        t0 = time.time()
        p1 = predict_with_model(cnn, eye_crops)
        t1 = time.time()
        # CNN-RNN
        t2 = time.time()
        p2 = predict_with_model(cnn_rnn, eye_crops)
        t3 = time.time()

        gt.append(label)
        pred_cnn.append(p1 if p1 is not None else -1)
        pred_cnn_rnn.append(p2 if p2 is not None else -1)

        times_cnn.append(t1 - t0)
        times_cnn_rnn.append(t3 - t2)

    return gt, pred_cnn, pred_cnn_rnn, times_cnn, times_cnn_rnn


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_dir", required=True, help="Path to labeled test dir with subfolders per class")
    parser.add_argument("--yolo", default="model/yolo_model.pt")
    parser.add_argument("--cnn", default="model/CNN_model.h5")
    parser.add_argument("--cnn_rnn", default="model/CNN_RNN_model.h5")
    parser.add_argument("--conf", type=float, default=0.45)
    args = parser.parse_args()

    print("Loading models...")
    yolo, cnn, cnn_rnn = load_models(args.yolo, args.cnn, args.cnn_rnn)
    print("Models loaded.")

    items = walk_dataset(args.test_dir)
    print(f"Found {len(items)} images in {args.test_dir}")

    gt, p_cnn, p_cnn_rnn, times_cnn, times_cnn_rnn = evaluate(yolo, cnn, cnn_rnn, items, conf=args.conf)

    # map numeric preds to labels: notebook mapping was [yawn=0,no_yawn=1,Closed=2,Open=3]
    label_map = {0: "yawn", 1: "no_yawn", 2: "Closed", 3: "Open", -1: "NoDetection"}

    pred_cnn_labels = [label_map.get(p, "NoDetection") for p in p_cnn]
    pred_cnn_rnn_labels = [label_map.get(p, "NoDetection") for p in p_cnn_rnn]

    print("\nCNN+YOLO classification report:\n")
    print(classification_report(gt, pred_cnn_labels, zero_division=0))
    print("Confusion matrix:\n", confusion_matrix(gt, pred_cnn_labels))
    print(f"Avg CNN inference time per image: {np.mean(times_cnn):.4f}s (std {np.std(times_cnn):.4f}s)")

    print("\nCNN-RNN+YOLO classification report:\n")
    print(classification_report(gt, pred_cnn_rnn_labels, zero_division=0))
    print("Confusion matrix:\n", confusion_matrix(gt, pred_cnn_rnn_labels))
    print(f"Avg CNN-RNN inference time per image: {np.mean(times_cnn_rnn):.4f}s (std {np.std(times_cnn_rnn):.4f}s)")


if __name__ == "__main__":
    main()
