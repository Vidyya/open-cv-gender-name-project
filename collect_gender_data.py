import argparse
import os
import cv2


def parse_args():
    parser = argparse.ArgumentParser(
        description="Collect gender training images from your webcam"
    )
    parser.add_argument(
        "--gender",
        required=True,
        choices=["male", "female"],
        help="Label for saved images: male or female",
    )
    parser.add_argument(
        "--output",
        default="dataset/train",
        help="Base folder for saving gender training images",
    )
    return parser.parse_args()


def ensure_directory(path):
    """Create the output directory if it does not already exist."""
    os.makedirs(path, exist_ok=True)
    return path


def next_image_path(directory):
    """Generate the next image filename using automatic numbering."""
    existing_files = [
        f for f in os.listdir(directory)
        if os.path.isfile(os.path.join(directory, f))
           and f.lower().endswith(('.png', '.jpg', '.jpeg'))
    ]

    next_index = 1
    for filename in existing_files:
        name, _ = os.path.splitext(filename)
        parts = name.split("_")
        if parts and parts[-1].isdigit():
            try:
                next_index = max(next_index, int(parts[-1]) + 1)
            except ValueError:
                continue

    return os.path.join(directory, f"img_{next_index:04d}.jpg")


def main():
    args = parse_args()
    save_dir = ensure_directory(os.path.join(args.output, args.gender))

    print("Starting gender image collector")
    print(f"Save gender: {args.gender}")
    print(f"Images will be stored in: {save_dir}")
    print("Press 's' to save the current frame, or 'q' to quit.")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open the webcam. Check camera permissions and try again.")
        return

    saved_count = 0
    while True:
        grabbed, frame = cap.read()
        if not grabbed:
            print("Error: Failed to read a frame from the webcam.")
            break

        # Show helpful text on the preview window.
        label = f"Gender: {args.gender.capitalize()} | Saved: {saved_count}"
        cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (255, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow("Collect Gender Data", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        if key == ord("s"):
            save_path = next_image_path(save_dir)
            cv2.imwrite(save_path, frame)
            saved_count += 1
            print(f"Saved image: {save_path}")

    cap.release()
    cv2.destroyAllWindows()
    print(f"Done. Total images saved: {saved_count}")


if __name__ == "__main__":
    main()
