import argparse
import os
import cv2
from datetime import datetime


def parse_args():
    parser = argparse.ArgumentParser(description="Collect gender training images from webcam")
    parser.add_argument(
        "--gender",
        required=True,
        choices=["male", "female"],
        help="Gender label for saved images",
    )
    parser.add_argument(
        "--output",
        default="dataset/train",
        help="Base output directory for gender images",
    )
    return parser.parse_args()


def ensure_directory(path):
    os.makedirs(path, exist_ok=True)
    return path


def next_image_name(directory, prefix="img", ext="jpg"):
    existing = [f for f in os.listdir(directory) if f.lower().endswith(ext)]
    if not existing:
        return f"{prefix}_001.{ext}"

    indices = []
    for name in existing:
        stem = os.path.splitext(name)[0]
        parts = stem.split("_")
        if parts and parts[-1].isdigit():
            indices.append(int(parts[-1]))
    next_index = max(indices, default=0) + 1
    return f"{prefix}_{next_index:03d}.{ext}"


def main():
    args = parse_args()
    output_dir = os.path.join(args.output, args.gender)
    ensure_directory(output_dir)

    capture = cv2.VideoCapture(0)
    if not capture.isOpened():
        print("Failed to open webcam. Check your camera device.")
        return

    print("Press 's' to save the current frame, 'q' to quit.")
    print(f"Saving images to: {output_dir}")

    saved = 0
    while True:
        grabbed, frame = capture.read()
        if not grabbed or frame is None:
            print("Failed to read frame from webcam.")
            break

        label = f"Gender: {args.gender.capitalize()} | Saved: {saved}"
        cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imshow("Collect Gender Images", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            filename = next_image_name(output_dir)
            filepath = os.path.join(output_dir, filename)
            cv2.imwrite(filepath, frame)
            saved += 1
            print(f"Saved {filepath}")

    capture.release()
    cv2.destroyAllWindows()
    print(f"Finished. Total images saved: {saved}")


if __name__ == "__main__":
    main()
