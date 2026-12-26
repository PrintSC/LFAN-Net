# LFAN-Net

Reference implementation of **LFAN-Net: Label-Guided Frequency Alignment Network for UAV Tiny Object Detection**.

This implementation follows the manuscript equations. The reported results come from separate training runs. Accuracy and throughput have yet to be reproduced with this release.

At each selected level, RF-SEB and both LSSM stages use the same predicted object prior. Training mixes the predicted prior into box guidance with a quadratic ramp to 8% over 8,000 forward steps. Inference uses the predicted prior alone. RF-SEB combines amplitude modulation and boundary-guided phase correction. Each LSSM stage scans rows, columns and both diagonals in both directions, with one state per channel and direction and zero state at each boundary.

The default loss weights are 0.10 for spectral supervision and 0.30 for task alignment. Prior and pixel gate weights are 0.50 and 0.30. For the coefficients left unspecified in the paper, this implementation uses 0.75 for edge emphasis, 1.5 for the separation penalty, and 0.30 and 0.45 for the patch gate and step losses.

Use a fresh model for this architecture. Older serialized convolutional models use the legacy forward path when loaded directly. Their convolution weights cannot initialize recurrent transitions.

## Overview

LFAN-Net is designed for tiny object detection in remote sensing scenes. It introduces label-guided frequency alignment modules into a compact one-stage detection framework to improve tiny-object feature representation under dense layouts, scale variation, and complex background interference.

![Overview of LFAN-Net](assert/Figure2_Overview.png)

![LFAN module illustration](assert/LSSM.png)

![VisDrone visualization](assert/VisDrone_Show.png)

![Dataset-level metrics](assert/LFAN_Metrics_Datasets.png)

## Directory Structure

```text
LFAN-Net/
+-- assert/                 # Paper figures and visual materials
+-- cfg/                    # Model and dataset configuration files
|   +-- datasets/           # AI-TOD, VisDrone, and UAVDT YAML files
|   +-- models/FAN-Net/     # LFAN-Net model YAML files
+-- cli/                    # Command-line argument parser
+-- data/                   # Dataset loading and augmentation code
+-- engine/                 # Training, validation, prediction, and runtime engine
+-- hub/                    # Compatibility utilities retained from the training framework
+-- models/                 # Detection model interface
+-- nn/                     # Network definitions, including LFAN modules
+-- utils/                  # Losses, metrics, plotting, and training utilities
+-- train.py                # Main training entrance
+-- pyproject.toml          # Python package metadata and dependencies
+-- version.py              # Project version
```

The core LFAN implementation is located in:

```text
nn/modules/fan.py
```

The model configuration files are located in:

```text
cfg/models/FAN-Net/
```

## Installation

Create a Python environment and install the package in editable mode:

```bash
conda create -n lfan python=3.10 -y
conda activate lfan
pip install -e .
```

If PyTorch is not installed, install the version matching your CUDA environment. For example:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

If OpenCV is missing, install it with:

```bash
pip install opencv-python
```

## Dataset Preparation

Datasets are not included in this repository. Please download AI-TOD, VisDrone, or UAVDT from their official sources and organize them in the normalized detection-label format used by the provided dataset configuration files.

Dataset configuration templates are provided:

```text
cfg/datasets/AI-TOD.yaml
cfg/datasets/VisDrone.yaml
cfg/datasets/UAVDT.yaml
```

Before training, edit the selected YAML file and set the dataset root path correctly. A typical dataset structure is:

```text
dataset_root/
+-- images/
|   +-- train/
|   +-- val/
+-- labels/
    +-- train/
    +-- val/
```

## Training

For the M-scale model, use a dataset YAML with class IDs matching your converted labels. Set the device, resolution and batch size for your hardware. The default schedule is 400 epochs with cosine decay and SGD momentum 0.937.

```bash
python train.py --model cfg/models/FAN-Net/lfan_m.yaml --data cfg/datasets/VisDrone.yaml --pretrained false
```

Examples for the three datasets:

```bash
python train.py --model cfg/models/FAN-Net/lfan_n.yaml --data cfg/datasets/AI-TOD.yaml --pretrained false
python train.py --model cfg/models/FAN-Net/lfan_m.yaml --data cfg/datasets/VisDrone.yaml --pretrained false
python train.py --model cfg/models/FAN-Net/lfan_n.yaml --data cfg/datasets/UAVDT.yaml --pretrained false
```

The loader resolves the following scale names using the shared fan_net.yaml and fan_net_fast.yaml templates.

```text
lfan_n.yaml
lfan_s.yaml
lfan_m.yaml
lfan_l.yaml
lfan_x.yaml
```

An efficient variant is also provided:

```text
lfan_n_fast.yaml
lfan_s_fast.yaml
lfan_m_fast.yaml
lfan_l_fast.yaml
lfan_x_fast.yaml
```

Training outputs are saved under the path controlled by `--project` and `--name`. The default arguments are defined in:

```text
cli/parser.py
```

## Notes

- Pretrained `.pt` weights are not included.
- Datasets, labels, and experiment logs are not included.
- The default examples use `--pretrained false` to avoid relying on local pretrained weights.
- Dataset paths in YAML files must be updated before training.
- The figures used in the paper are placed in `assert/`.

## License

This code is released for academic research. The training framework is derived from an AGPL-3.0 codebase, and inherited license terms should be respected.
