# LPMSNet

## Fine-Grained Vision-Language Alignment based on Learning Prompts and Multi-scale Score Maps for Robust Remote Sensing Building Change Detection

---

## 📖 Overview

Building Change Detection (BCD) is a pivotal task in remote sensing, focusing on identifying structural changes to buildings over time in a given geographic region. With the maturation of CLIP-based multi-modal learning, Vision-Language (V-L) guided BCD has become a viable and promising direction.

However, despite significant advances in Remote Sensing (RS) V-L learning, existing BCD methods still face three persistent challenges in CLIP-based multi-modal processing:

1. **Bridging the domain gap** of CLIP between natural and RS images
2. **Adapting rigid prompt templates** for the BCD task
3. **Overcoming the limitations** of high-level V-L fusion that overlooks low-level details

To address these issues, we propose **LPMSNet**, a fine-grained image-text matching network based on **Learning Prompts** and **Multi-scale Score maps** for BCD.

---

## 🔑 Method

![LPMSNet Architecture](./overall.png)

### Dynamic Learnable Prompting Mechanism

We design a dynamic learnable prompting mechanism that introduces **fine-grained semantic modulation**. This mechanism leverages a pre-constructed remote sensing object vocabulary and learnable prompt vectors to achieve multi-level semantic adaptation through cross-scale image-text alignment.

### Multi-scale Score Map Guided Feature Fusion

We propose a **multi-scale score map guided feature fusion module**, which utilizes the score maps as attention weights to perform weighted fusion of multi-scale visual features, thereby enhancing the localization of change regions and boundaries. This enables simultaneous pixel-level feature alignment and high-level semantic interaction.

---

## 📊 Experimental Results

LPMSNet demonstrates state-of-the-art performance across four widely-used BCD datasets.

![Experimental Results](./table.png)

---

## 🛠️ Installation

### System Requirements

- **Linux** (recommended)
- Python ≥ 3.8
- CUDA ≥ 11.1 (for GPU support)

### Dependencies

```bash
pip install -r requirements.txt
```

---

## 🚀 Quick Start

### Training

```bash
sh tools/train.sh
```

### Testing

```bash
sh tools/test.sh
```

---

## 📂 Project Structure

```
LPMSNet/
├── configs/              # Configuration files
├── datasets/             # Dataset loaders
├── docs/                 # Documentation
├── lib/                  # Core library modules
├── libs/                 # Additional library modules
├── pretrained/           # Pre-trained model weights
├── smp/                  # Segmentation Models PyTorch
├── tools/
│   ├── train.sh          # Training script
│   └── test.sh           # Testing script
├── LICENSE.txt
├── README.md
├── requirements.txt
├── setup.py
├── test.py
└── train.py
```

---

## 🔗 Related Work

This project builds upon and is inspired by:

- **ChangeCLIP** — CLIP-based change detection framework
- **DenseCLIP** — Dense vision-language matching with learned prompts

---

## 📄 Citation

If you find this work useful in your research, please cite:

```bibtex
@article{lpmsnet,
  title={LPMSNet: Fine-Grained Vision-Language Alignment based on Learning Prompts and Multi-scale Score Maps for Robust Remote Sensing Building Change Detection},
  author={Hu Yang},
  year={2026}
}
```

---

## 📧 Contact

For questions, issues, or collaborations, please open an issue or contact the author.

---

*License to be determined.*
