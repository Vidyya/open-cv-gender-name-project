"""download_models.py
Download OpenCV DNN face detector model files into models/.

Usage:
  python download_models.py

This will try a couple of known locations and save files to models/deploy.prototxt
and models/res10_300x300_ssd_iter_140000.caffemodel
"""

import os
import sys
from pathlib import Path

try:
    import requests
except Exception:
    print("ERROR: requests not installed. Run: pip install requests")
    sys.exit(1)

try:
    from tqdm import tqdm
except Exception:
    tqdm = None


def download(url, dest_path):
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        r = requests.get(url, stream=True, timeout=30)
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        if tqdm:
            with open(dest_path, "wb") as f, tqdm(
                total=total, unit="B", unit_scale=True, desc=dest_path.name
            ) as p:
                for chunk in r.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        p.update(len(chunk))
        else:
            with open(dest_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
        print("Saved", dest_path)
        return True
    except Exception as e:
        print("Failed to download", url, e)
        return False


def main():
    model_dir = Path("models")
    proto = model_dir / "deploy.prototxt"
    model = model_dir / "res10_300x300_ssd_iter_140000.caffemodel"

    urls = {
        "proto": [
            "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt"
        ],
        "model": [
            "https://raw.githubusercontent.com/opencv/opencv_3rdparty/master/dnn_models/res10_300x300_ssd_iter_140000.caffemodel",
            "https://github.com/opencv/opencv_3rdparty/raw/master/dnn_models/res10_300x300_ssd_iter_140000.caffemodel",
        ],
    }

    if proto.exists() and model.exists():
        print("Model files already exist in models/.")
        return

    success = True
    if not proto.exists():
        ok = False
        for u in urls["proto"]:
            ok = download(u, proto)
            if ok:
                break
        success = success and ok

    if not model.exists():
        ok = False
        for u in urls["model"]:
            ok = download(u, model)
            if ok:
                break
        success = success and ok

    if not success:
        print("\nOne or more downloads failed. You can download files manually:")
        print(
            "- deploy.prototxt: https://github.com/opencv/opencv/blob/master/samples/dnn/face_detector/deploy.prototxt"
        )
        print(
            "- res10_300x300_ssd_iter_140000.caffemodel: search online or use OpenCV repo examples"
        )
    else:
        print("\nAll model files downloaded successfully to models/.")


if __name__ == "__main__":
    main()
