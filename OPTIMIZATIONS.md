# Optimization Improvements

Practical ways to improve runtime and accuracy:

- Use OpenCV DNN detector: faster than HOG on CPU and more accurate for faces in varied poses.
- Use TensorFlow GPU build: install `tensorflow` with GPU support and appropriate drivers/CUDA/cuDNN.
- Reduce model input size for speed; increase for accuracy as needed.
- Use lower `process_scale` in `main.py` to trade off speed vs detection reliability.
- Use batched predictions when multiple faces are detected to leverage vectorized inference.
- Preload and reuse tensors where possible; minimize per-frame Python-level preprocessing.
- Use `tf.function` to wrap prediction pipeline if integrating into a TF graph for micro-optimizations.
- Consider converting the gender model to TensorFlow Lite or ONNX for faster CPU inference.
- Cache known face encodings in a file (pickle) to avoid recomputing every run.
- Save aligned face crops for training to improve model robustness.

Implementation notes in this repo:
- `main.py` uses threaded capture and encode-interval to reduce CPU load.
- To further optimize, consider collecting face crops and computing encodings offline, then loading a single numpy archive of encodings.
