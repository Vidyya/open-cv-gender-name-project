"""train_faces.py

Generate face embeddings for each person in dataset/faces/ using DeepFace.

Output file (pickle): models/face_embeddings.pkl
Each entry is a dict:
    {"name": person_name, "embedding": embedding_vector}

Beginner notes:
- Put one or more reference images per person in dataset/faces/<person_name>/
- This script uses DeepFace.represent() to compute embeddings.
- If an image fails, it will be skipped and the script continues.
- Run: python train_faces.py
"""

import os
import sys
import time
import argparse
import pickle
from deepface import DeepFace


DB_DIR = "dataset/faces"
OUT_PATH = "models/face_embeddings.pkl"
DEFAULT_MODEL = "Facenet"  # DeepFace embedding model to use by default
RETRIES = 3
RETRY_DELAY = 2


def parse_args():
    parser = argparse.ArgumentParser(description="Generate DeepFace embeddings for dataset/faces/")
    parser.add_argument("--db", default=DB_DIR, help="Path to faces DB folder (dataset/faces)")
    parser.add_argument("--out", default=OUT_PATH, help="Output pickle path")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="DeepFace model name (Facenet by default)")
    return parser.parse_args()


def is_image_file(filename):
    """Rudimentary check for image file extensions."""
    lower = filename.lower()
    return lower.endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.gif'))


def main():
    args = parse_args()
    db_dir = args.db
    out_path = args.out
    model_name = args.model

    if not os.path.isdir(db_dir):
        print(f"Dataset folder not found: {db_dir}")
        sys.exit(1)

    embeddings = []
    total_images = 0
    skipped = 0

    # Walk each person folder inside dataset/faces
    for person_name in sorted(os.listdir(DB_DIR)):
        person_dir = os.path.join(DB_DIR, person_name)
        if not os.path.isdir(person_dir):
            continue

        for fname in sorted(os.listdir(person_dir)):
            if not is_image_file(fname):
                continue

            total_images += 1
            img_path = os.path.join(person_dir, fname)
            # Try multiple times in case DeepFace needs to download model weights
            reps = None
            last_err = None
            for attempt in range(1, RETRIES + 1):
                try:
                    reps = DeepFace.represent(img_path=img_path, model_name=model_name, enforce_detection=False)
                    last_err = None
                    break
                except Exception as e:
                    last_err = e
                    print(f"Attempt {attempt} failed for {img_path}: {e}")
                    if attempt < RETRIES:
                        time.sleep(RETRY_DELAY)

            if last_err is not None and reps is None:
                print(f"Failed to process {img_path} after {RETRIES} attempts: {last_err}")
                print("If this is a model download issue, consider running the script with internet access or manually placing the model weights under ~/.deepface/weights/")
                skipped += 1
                continue

            # reps is usually a list of dicts; extract embedding from reps[0]['embedding']
            if reps is None:
                print(f"Warning: no representation returned for {img_path}; skipping")
                skipped += 1
                continue

            try:
                if isinstance(reps, list) and len(reps) > 0 and 'embedding' in reps[0]:
                    emb = reps[0]['embedding']
                elif isinstance(reps, dict) and 'embedding' in reps:
                    emb = reps['embedding']
                elif isinstance(reps, (list, tuple)):
                    emb = reps
                else:
                    print(f"Unexpected representation format for {img_path}; skipping")
                    skipped += 1
                    continue

                embeddings.append({"name": person_name, "embedding": emb})
                print(f"Embedding generated for {person_name}/{fname}")
            except Exception as e:
                print(f"Error extracting embedding for {img_path}: {e}")
                skipped += 1
                continue

    # Ensure output directory exists
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    # Save embeddings to pickle
    try:
        with open(out_path, "wb") as f:
            pickle.dump(embeddings, f)
        print(f"Saved {len(embeddings)} embeddings to {out_path}")
    except Exception as e:
        print(f"Failed to save embeddings: {e}")
        sys.exit(1)

    print(f"Total images scanned: {total_images}, skipped: {skipped}, embeddings saved: {len(embeddings)}")


if __name__ == "__main__":
    main()

