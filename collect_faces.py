"""collect_faces.py
Collect and save face images for a person using the webcam.

Usage:
  python collect_faces.py --name sreevidya --count 50
"""

import sys
import argparse
import cv2
from pathlib import Path
from deepface import DeepFace


def parse_args():
    parser = argparse.ArgumentParser(description="Collect face images for a person")
    parser.add_argument(
        "--name", required=True, help="Person name (folder will be created under dataset/faces)"
    )
    parser.add_argument("--count", type=int, default=50, help="Number of face images to collect")
    parser.add_argument("--output", default="dataset/faces", help="Base output folder")
    return parser.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.output) / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open webcam.")
        sys.exit(1)

    print(f'Press SPACE to capture a face image. Collecting {args.count} images for "{args.name}".')
    collected = 0
    idx = len(list(out_dir.glob("*.jpg")))

    while collected < args.count:
        ret, frame = cap.read()
        if not ret:
            print("WARNING: Unable to read frame from webcam.")
            break

        display = frame.copy()
        cv2.putText(
            display,
            f"{collected}/{args.count} - Press SPACE to save, q to quit",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )
        cv2.imshow("Collect Faces", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == 32:  # SPACE
            # detect faces using DeepFace
            try:
                results = DeepFace.extract_faces(
                    frame, detector_backend="opencv", enforce_detection=False
                )
                if not results or len(results) == 0:
                    print("No face detected, try again.")
                    continue

                # take first detected face
                face_crop = results[0]["face"]
                if face_crop.size == 0:
                    print("Detected empty face crop, skipping.")
                    continue

                # face_crop is already RGB float [0,1], convert to uint8 BGR for saving
                face_bgr = (face_crop * 255).astype("uint8")
                face_bgr = cv2.cvtColor(face_bgr, cv2.COLOR_RGB2BGR)
                save_path = out_dir / f"{args.name}_{idx:04d}.jpg"
                cv2.imwrite(str(save_path), face_bgr)
                idx += 1
                collected += 1
                print(f"Saved {save_path}")
            except Exception as e:
                print(f"Face detection error: {e}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
