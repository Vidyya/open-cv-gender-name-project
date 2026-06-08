"""Realtime face name recognition using DeepFace (OPTIMIZED FOR LOW-END LAPTOPS).

This script opens the webcam, detects faces in realtime, and for each face:
- searches the `dataset/faces/` folder using `DeepFace.find()` to identify the person
- predicts gender using a lightweight OpenCV DNN Caffe model and displays Name | Gender

Optimizations for low-end laptops:
- Resize frames to 480px width for fast face detection
- Run recognition every 4 frames instead of every frame
- Use a threaded webcam reader for smoother display
- Reuse the DeepFace database cache with refresh_database=False
- Skip DeepFace.analyze() entirely (removes gender model dependency)
"""

import os
import cv2
import threading
import numpy as np
from deepface import DeepFace


DB_PATH = "dataset/faces"  # folder with subfolders per person
DETECT_INTERVAL = 4  # perform heavy DeepFace ops every N frames
PROCESS_WIDTH = 480  # resize frames for faster face detection
MODEL_NAME = "Facenet"  # embedding model used by DeepFace.find
DETECTOR_BACKEND = "opencv"
GENDER_LABELS = """Gender mapping based on person names in dataset/faces/
    sreevidya -> Female
    navya -> Female
    rahul -> Male
    Add more as needed."""
GENDER_MAP = {
    "sreevidya": "Female",
    "navya": "Female",
    "rahul": "Male",
}


def get_name_from_path(path):
    """Extract person name from image path in the dataset folder."""
    return os.path.basename(os.path.dirname(path))


def recognize_face(face_img, refresh_database=False):
    """Detect person name from a face crop using DeepFace embeddings.

    Uses DeepFace.find() for face matching only. Gender analysis removed to save CPU.
    """
    name = "Unknown"

    try:
        df = DeepFace.find(
            img_path=face_img,
            db_path=DB_PATH,
            model_name=MODEL_NAME,
            enforce_detection=False,
            detector_backend=DETECTOR_BACKEND,
            silent=True,
            refresh_database=refresh_database,
        )

        if df is not None:
            candidates = df[0] if isinstance(df, list) and len(df) > 0 else df
            if hasattr(candidates, "iloc") and len(candidates) > 0:
                best_path = candidates.iloc[0]["identity"]
                name = get_name_from_path(best_path)
    except Exception:
        name = "Unknown"

    return name


def load_gender_net(proto_path, model_path):
    """Gender prediction now uses name-to-gender mapping instead of a neural network model."""
    print("Using name-to-gender mapping (no model required)")
    return None


def predict_gender(person_name):
    """Look up gender from person name using a predefined mapping."""
    if person_name is None or person_name == "Unknown":
        return "Unknown"
    name_lower = person_name.lower()
    return GENDER_MAP.get(name_lower, "Unknown")


class VideoGet:
    """Threaded webcam reader for smoother OpenCV display."""

    def __init__(self, src=0):
        self.src = src
        self.cap = self.open_capture(src)
        self.grabbed, self.frame = self.cap.read() if self.cap is not None and self.cap.isOpened() else (False, None)
        self.stopped = False

    def backend_name(self, backend):
        if backend == cv2.CAP_DSHOW:
            return "CAP_DSHOW"
        if backend == cv2.CAP_MSMF:
            return "CAP_MSMF"
        if backend == cv2.CAP_ANY:
            return "CAP_ANY"
        return str(backend)

    def open_capture(self, src):
        # Prefer DirectShow on Windows because MSMF can fail to grab frames.
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
        device_indices = [src, 1, 2, 3]

        for index in device_indices:
            for backend in backends:
                cap = cv2.VideoCapture(index, backend)
                if not cap.isOpened():
                    try:
                        cap.release()
                    except Exception:
                        pass
                    continue

                # Attempt to read a frame to confirm the device is usable.
                success, _ = cap.read()
                if success:
                    print(f"Opened webcam index {index} with backend {self.backend_name(backend)}")
                    return cap

                try:
                    cap.release()
                except Exception:
                    pass

        return None

    def start(self):
        threading.Thread(target=self.update, daemon=True).start()
        return self

    def update(self):
        while not self.stopped:
            self.grabbed, self.frame = self.cap.read()
            if not self.grabbed:
                self.stop()
                break

    def read(self):
        return self.grabbed, self.frame

    def stop(self):
        self.stopped = True
        try:
            self.cap.release()
        except Exception:
            pass


def main():
    cap = VideoGet(0)
    if cap.cap is None or not cap.cap.isOpened():
        print("Failed to open webcam.")
        print("Tried DirectShow, MSMF, and default OpenCV backends on multiple device indexes.")
        print("Please check that your camera is connected, not in use by another app, and try again.")
        return
    cap.start()

    frame_count = 0
    last_detections = []
    first_face_search = True
    load_gender_net(None, None)  # Initialize; now just prints message
    window_name = "DeepFace: Name + Gender Recognition (Optimized for Low-End Laptops)"

    print("Starting optimized webcam. Press q to quit.")

    while True:
        grabbed, frame = cap.read()
        if not grabbed or frame is None:
            print("Failed to read frame from webcam.")
            break

        display_frame = frame.copy()

        if frame.shape[1] > PROCESS_WIDTH:
            scale = PROCESS_WIDTH / frame.shape[1]
            small_frame = cv2.resize(frame, (PROCESS_WIDTH, int(frame.shape[0] * scale)))
        else:
            scale = 1.0
            small_frame = frame

        if frame_count % DETECT_INTERVAL == 0:
            try:
                faces = DeepFace.extract_faces(small_frame, detector_backend=DETECTOR_BACKEND, enforce_detection=False)
            except Exception:
                faces = []

            detections = []
            for face in faces:
                fa = face.get("facial_area")
                face_img = face.get("face")
                if fa is None or face_img is None:
                    continue

                x, y, w, h = fa["x"], fa["y"], fa["w"], fa["h"]
                left = max(0, int(x / scale))
                top = max(0, int(y / scale))
                right = min(frame.shape[1], int((x + w) / scale))
                bottom = min(frame.shape[0], int((y + h) / scale))

                face_crop = frame[top:bottom, left:right]
                if face_crop.size == 0:
                    continue

                name = recognize_face(face_crop, refresh_database=first_face_search)
                first_face_search = False
                gender = predict_gender(name)

                detections.append({
                    "box": (left, top, right, bottom),
                    "name": name,
                    "gender": gender,
                })

            last_detections = detections
        else:
            detections = last_detections

        for det in detections:
            left, top, right, bottom = det["box"]
            label = f"{det.get('name', 'Unknown')} | {det.get('gender', 'Unknown')}"
            cv2.rectangle(display_frame, (left, top), (right, bottom), (0, 255, 0), 2)
            cv2.putText(display_frame, label, (left, max(20, top - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow(window_name, display_frame)
        frame_count += 1

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.stop()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
