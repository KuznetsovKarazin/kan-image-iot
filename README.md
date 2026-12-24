# KAN-based Person Detection for IoT Devices

A lightweight implementation of Kolmogorov-Arnold Network (KAN) for efficient person detection on resource-constrained IoT devices.

## Overview

This project implements an efficient person detection model using the KAN architecture. The model is designed to run on resource-constrained IoT devices while maintaining good accuracy. It uses a lightweight CNN preprocessor combined with KAN to achieve an optimal balance between model size, inference time, and detection accuracy.

## Features

- **Lightweight Architecture**: Optimized for IoT deployment with minimal memory footprint
- **GPU-accelerated Training**: Supports CPU and GPU training with mixed precision
- **Advanced Regularization**: Implements techniques like MixUp, CutMix, and stochastic depth
- **Comprehensive Analysis**: Detailed metrics and visualizations for model performance
- **Google Colab Support**: Easy setup for GPU-accelerated training in Colab

## Requirements

- Python 3.10+
- PyTorch 2.0+
- CUDA 11.0+ (for GPU acceleration)
- See `requirements.txt` for complete dependencies

## Installation

```bash
# Clone the repository
git clone https://github.com/KuznetsovKarazin/kan-image-iot.git
cd kan-image-iot

# Create and activate virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Dataset

The model is trained on a subset of the Visual Wake Words (VWW) dataset, which consists of images with and without people. The dataset preparation script will automatically download and process the dataset.

```bash
# Prepare the dataset
python reproducibility/ivano-03/scripts/prepare_dataset.py
```

## Training

```bash
# Train on CPU
python src/train.py

# Train on GPU with mixed precision
python src/train.py --device cuda --precision mixed

# Train with custom parameters
python src/train.py --batch_size 128 --lr 0.003
```

## Evaluation

```bash
# Evaluate the trained model
python src/analyze.py

# Evaluate a specific model checkpoint
python src/analyze.py --model_path experiment_data/your_experiment/models/kan_person_detector_best.pt
```

## Presets & Inference

Preset architectures are available in `configs/` (`fastres_se_compact.json`, `fastres_se_wide.json`, `mbconv_se_isoparam.json`) and can be trained via `python src/train.py --config configs/<preset>.json`.

```bash
# Export a compact FP32 deployment checkpoint (strips optimizer/EMA/history state)
python src/export_deploy.py \
  --checkpoint experiment_data/your_experiment/models/kan_person_detector_best.pt

# Run single-image or folder inference (uses frozen threshold if present, else 0.5)
python src/infer.py \
  --input path/to/image_or_dir \
  --checkpoint experiment_data/your_experiment/models/kan_person_detector_deploy_fp32.pt \
  --device auto --benchmark --json_out predictions.json
```

## Google Colab

For GPU-accelerated training in Google Colab, see the `colab_setup.ipynb` notebook.

## Model Architecture

The model consists of two main components:
1. **CNN Preprocessor**: Lightweight convolutional layers for feature extraction
2. **KAN Network**: Kolmogorov-Arnold Network for efficient classification

## Results

- **Model Size**: ~0.4 MB
- **Accuracy**: ~82% on test set
- **Inference Time**: ~5ms per image (batch mode) on CPU

## Publications

- **Sensor characterization.** Faggi et al. [Sensor-System Characterization of CNN-KAN Person Detection on Dual-Tier IoT Platforms With Uncertainty Quantification](https://doi.org/10.1109/OJIM.2026.3712887). *IEEE Open Journal of Instrumentation and Measurement* (2026).

### Related research

- **Quantization study.** Faggi et al. [Hybrid CNN-KAN Architectures for Ultra-Compact Person Detection on IoT Devices: A Systematic Evaluation of Quantization Strategies](https://doi.org/10.1109/ACCESS.2026.3693881). *IEEE Access* (2026).
- **Earlier work on resource-constrained image processing.** Shaushenova et al. [Implementation of Kolmogorov–Arnold Networks for Efficient Image Processing in Resource-Constrained Internet of Things Devices](https://doi.org/10.3390/technologies13040155). *Technologies* (2025).

## Reproducibility

For the microcontroller measurements, see the [latency and energy artifacts at commit 1e3180c](https://github.com/KuznetsovKarazin/kan-image-iot/tree/1e3180cee1bfd613a69ae3ddd398628f500dd67a). Report the code revision, model, quantization settings and board used.

## Citation

<details>
<summary>Cite the articles (BibTeX)</summary>

```bibtex
@article{faggi2026sensor,
  author  = {Faggi, Daniele and Kuznetsov, Oleksandr and Frontoni, Emanuele},
  title   = {{Sensor-System Characterization of CNN-KAN Person Detection on Dual-Tier IoT
             Platforms With Uncertainty Quantification}},
  journal = {IEEE Open Journal of Instrumentation and Measurement},
  year    = {2026},
  doi     = {10.1109/OJIM.2026.3712887}
}

@article{faggi2026hybrid,
  author  = {Faggi, Daniele and Kuznetsov, Oleksandr and Mereu, Stefano and Galdelli,
             Alessandro and Frontoni, Emanuele and Arnesano, Marco},
  title   = {{Hybrid CNN-KAN Architectures for Ultra-Compact Person Detection on IoT Devices: A
             Systematic Evaluation of Quantization Strategies}},
  journal = {IEEE Access},
  year    = {2026},
  doi     = {10.1109/ACCESS.2026.3693881}
}
```

</details>

### Original KAN reference

Ziming Liu, Yixuan Wang, Sachin Vaidya, Fabian Ruehle, James Halverson, Marin Soljačić, Thomas Y. Hou and Max Tegmark. [KAN: Kolmogorov-Arnold Networks](https://arxiv.org/abs/2404.19756) (2024).

```bibtex
@article{liu2024kan,
  title   = {{KAN}: Kolmogorov-Arnold Networks},
  author  = {Liu, Ziming and Wang, Yixuan and Vaidya, Sachin and Ruehle, Fabian and
             Halverson, James and Soljačić, Marin and Hou, Thomas Y. and Tegmark, Max},
  journal = {arXiv preprint arXiv:2404.19756},
  year    = {2024}
}
```

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Contact

- Oleksandr Kuznetsov - oleksandr.o.kuznetsov@gmail.com
- Project Link: https://github.com/KuznetsovKarazin/kan-image-iot

## Acknowledgments

- Python library to work with the Visual Wake Words Dataset (https://github.com/Mxbonn/visualwakewords)
- KAN implementation based on pykan (https://github.com/KindXiaoming/pykan)