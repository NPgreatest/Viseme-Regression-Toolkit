# scripts/generate_pseudo_labels.py
import mediapipe as mp
import cv2
import numpy as np
import os
import json

mp_face = mp.solutions.face_mesh

def mouth_open_ratio(landmarks):
    top = landmarks[13].y
    bottom = landmarks[14].y
    return abs(bottom - top)

def process_video(path):
    cap = cv2.VideoCapture(path)
    ratios = []
    with mp_face.FaceMesh(static_image_mode=False, max_num_faces=1) as fm:
        while True:
            ret, frame = cap.read()
            if not ret: break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = fm.process(rgb)
            if not result.multi_face_landmarks:
                ratios.append(0)
                continue
            lm = result.multi_face_landmarks[0].landmark
            ratios.append(mouth_open_ratio(lm))
    ratios = np.array(ratios)
    # quantize into 6 classes
    bins = np.percentile(ratios, [10, 25, 40, 55, 70])
    labels = np.digitize(ratios, bins)
    return labels.tolist()

if __name__ == "__main__":
    labels = process_video("data/raw/demo.mp4")
    json.dump(labels, open("data/labels/demo.json", "w"))
