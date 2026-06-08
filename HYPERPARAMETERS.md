# Hyperparameter Tuning Suggestions

This project uses a small CNN for gender classification. Here are practical tuning suggestions:

- Input size: 64x64 is fast; increasing to 96x96 or 128x128 can improve accuracy but slows inference.
- Batch size: 16-64 depending on GPU/CPU memory. Larger batches stabilize gradients but require more memory.
- Learning rate: start with 1e-4; try 3e-4 or 1e-5 based on validation behavior.
- Optimizers: `Adam` works well; try `RMSprop` or SGD with momentum for different dynamics.
- Regularization: L2 (`1e-4`) and Dropout (`0.3-0.6`) help prevent overfitting.
- Augmentation: increase rotation_range, brightness_range, width/height shift to improve robustness.
- Epochs: 10-50 depending on dataset size; use EarlyStopping.
- Class imbalance: if classes are imbalanced, use class_weight or oversample minority class.

Automated tuning options:
- Use KerasTuner to explore learning rate, number of filters, and Dense layer sizes.
- Perform a small grid or random search over learning rates [1e-5,1e-3], batch sizes [16,32,64], and filter multipliers.

Quick example to try manually:
- `--epochs 25 --batch 32` then inspect validation accuracy.
- If validation lags training, increase regularization or reduce model capacity.
