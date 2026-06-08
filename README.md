# Gender Name Project

Real-time face recognition and gender detection using OpenCV, DeepFace, and TensorFlow/Keras.
DeepFace is easier to install on Windows (no dlib/CMake required) and offers excellent accuracy.

## Project structure

```
gender_name_project/
│
├── dataset/
│   ├── faces/           # face images for known people (one folder per person)
│   │   ├── sreevidya/
│   │   └── rahul/
│   │
│   └── train/           # training images for gender model
│       ├── male/
│       └── female/
│
├── models/
│   └── gender_model.h5  # trained Keras model
│
├── train_gender.py
├── collect_faces.py
├── main.py
├── requirements.txt
└── README.md
```

## Setup (Python 3.11)

1. Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install --upgrade pip
pip install -r requirements.txt
```

Note: DeepFace uses TensorFlow and OpenCV for face detection and embeddings, with no native C++ dependencies like dlib. Installation is straightforward on Windows.

### Optional: OpenCV DNN face detector

For even faster face detection you can use the OpenCV DNN SSD face detector. Download these files and place them into the `models/` folder:

- `deploy.prototxt` — model definition
- `res10_300x300_ssd_iter_140000.caffemodel` — pretrained weights

DeepFace already uses OpenCV as its default detector, so this is optional for further optimization.

## Collect faces

Use `collect_faces.py` to capture face images for a person (saves to `dataset/faces/<name>/`):

```powershell
python collect_faces.py --name sreevidya --count 50
```

Press SPACE to capture when your face is visible, press `q` to quit early.

## Prepare dataset for gender training

Place male/female images in `dataset/train/male` and `dataset/train/female`. Images should be cropped faces or full images — the training script will resize to 64x64.

## Train gender model

Train a binary CNN classifier and save the model to `models/gender_model.h5`:

```powershell
python train_gender.py --data dataset/train --output models/gender_model.h5 --epochs 15 --batch 32
```

## Run real-time recognition

Make sure `models/gender_model.h5` exists and `dataset/faces` contains at least one person's images. Then run:

```powershell
python main.py
```

The webcam window will display a bounding box with `Name | Gender` above each detected face. Press `q` to quit.

## Troubleshooting & Tips

- Webcam not opening: ensure no other application is using the camera and grant camera permissions to Python/VS Code. Try other camera indices (0, 1) if you have multiple devices.
- Empty `dataset/faces` embeddings: verify images contain clear frontal faces, not too small, and are standard image types (jpg/png). Re-run `collect_faces.py` with good lighting.
- Poor gender accuracy: increase dataset size, add diverse images (different lighting, ages, angles), use more epochs, or collect per-person real face crops. Consider balancing classes.
- Many false name matches: increase embedding matching strictness by lowering the distance threshold (< 0.6) in `main.py`, or collect multiple good images per person.
- Slow performance: install TensorFlow with GPU support, reduce `detect_interval` in `main.py`, or simplify the gender model.
- DeepFace first run: first execution may be slow as it downloads pretrained embedding models (~100MB for Facenet512). Subsequent runs are cached.
- GPU support: install `tensorflow-gpu` and appropriate CUDA/cuDNN drivers for significant speedup on GPU.

## Reducing false predictions (practical tips)

- Collect at least 30-100 varied face images per person using `collect_faces.py`.
- Use frontal face images and consistent lighting.
- Augment training data (the training script already uses basic augmentation).
- When training, monitor validation accuracy and avoid overfitting (EarlyStopping is enabled).
- If needed, increase input resolution (update both `train_gender.py` and `main.py`) but expect slower inference.


## License

This project is a simple educational example. Modify and use as you like.
