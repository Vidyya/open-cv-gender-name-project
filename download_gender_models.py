import os
import urllib.request

MODEL_DIR = "models"
GENDER_PROTO = "deploy_gender.prototxt"
GENDER_MODEL = "gender_net.caffemodel"

# These URLs point to a known OpenCV gender classification model repository.
GENDER_PROTO_URL = (
    "https://raw.githubusercontent.com/spmallick/learnopencv/master/AgeGender/deploy_gender.prototxt"
)
GENDER_MODEL_URL = (
    "https://github.com/spmallick/learnopencv/raw/master/AgeGender/gender_net.caffemodel"
)


def ensure_model_dir():
    os.makedirs(MODEL_DIR, exist_ok=True)
    print(f"Ensured model directory exists: {MODEL_DIR}")


def download_file(url, dest_path):
    print(f"Downloading {url}... ")
    try:
        urllib.request.urlretrieve(url, dest_path)
        print(f"Saved {dest_path}")
    except Exception as exc:
        raise RuntimeError(f"Failed to download {url}: {exc}") from exc


def main():
    ensure_model_dir()

    proto_path = os.path.join(MODEL_DIR, GENDER_PROTO)
    model_path = os.path.join(MODEL_DIR, GENDER_MODEL)

    download_file(GENDER_PROTO_URL, proto_path)
    download_file(GENDER_MODEL_URL, model_path)

    print("\nGender model files downloaded successfully.")
    print(f"- {proto_path}")
    print(f"- {model_path}")


if __name__ == "__main__":
    main()
