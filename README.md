# Solar panel fault detection

An image classification pipeline for labeled solar panel photographs. The course notebook used TensorFlow. This standalone PyTorch implementation keeps its MobileNetV2 transfer-learning design.

## Quick start

Use Python 3.11 or 3.12. Run these commands in the cloned repository. The demo needs no external dataset.

```bash
git clone https://github.com/PiYusH9805/solar-panel-fault-detection.git
cd solar-panel-fault-detection
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux or macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
python -m unittest -v
```

Activate the environment with the command for your OS before installing dependencies. The entry point is **main.py** and the tests are in **test_main.py**. Generated files stay in **outputs/**.

## Offline demo

The default command generates striped images with and without a synthetic mark. It runs a single epoch using a randomly initialized frozen backbone, saves and reloads the checkpoint, evaluates the test split and predicts one image. It checks the code path only. No trained solar model or real panel photos were included in the course archive.

## Train on photographs

Prepare **data/train**, **data/val** and **data/test**, each with identical class folders containing labeled JPEG or PNG images. For example, use `data/train/healthy/001.jpg` and `data/train/defective/002.jpg`. Keep images of the same panel or inspection session in one split to prevent leakage.

```bash
python main.py --data data --epochs 8
python main.py --predict data/test/healthy/003.jpg
```

Replace the example path with a real test photo. The first training run downloads ImageNet weights. CUDA is used when available. On CPU, reduce the batch size in main.py if memory is limited.

## Model and evaluation

Images are resized to 224 × 224 RGB, converted to tensors and normalized with ImageNet statistics. Training adds random horizontal flips. MobileNetV2 extracts features with frozen parameters and fixed batch statistics. Adam trains the new classification layer. Validation macro F1 selects **outputs/model/best.pt**. The checkpoint includes the ordered class names.

**outputs/model/metrics.json** reports test precision, recall, F1 and a confusion matrix in label order. Each row is an actual class and each column a prediction. Check defective panels predicted as healthy, since these false negatives can be hidden by high overall accuracy. Confirm suspected faults through inspection. No field accuracy is claimed.

The original implementation guide references [SolarFCD](https://github.com/VS-EYE/SolarFCD).

## Background

Adapted from a PW Skills course exercise. The implementation separates the runnable demo from private course materials and datasets.
