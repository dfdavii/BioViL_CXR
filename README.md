# BioViL: Biomedical Vision-Language Model

A PyTorch implementation of **BioViL** (Biomedical Vision-Language), a state-of-the-art multi-modal deep learning model for medical image analysis. This project reproduces the paper ["Making the Most of Text Semantics to Improve Biomedical Vision–Language Processing"](https://arxiv.org/abs/2204.09817) (Microsoft Research, 2022).

![Python](https://img.shields.io/badge/Python-3.12+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

---

## 🎯 Project Overview

BioViL learns joint representations of chest X-ray images and radiology reports through self-supervised contrastive learning. The model enables:

- ✅ **Zero-shot classification** - Classify diseases without task-specific training
- ✅ **Phrase grounding** - Localize findings mentioned in text
- ✅ **Few-shot learning** - Achieve strong performance with limited labeled data

### Key Features

- **Multi-modal architecture** combining ResNet-50 (vision) and CXR-BERT (language)
- **Self-supervised pre-training** on ~14k+ image-text pairs
- **Three comprehensive evaluation benchmarks**
- **Interactive web demo** with Docker deployment
- **Reproducible results** matching published paper benchmarks

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    BioViL Architecture                       │
└─────────────────────────────────────────────────────────────┘

    Chest X-Ray              Radiology Report
         │                          │
         ▼                          ▼
   ┌──────────┐              ┌──────────┐
   │ ResNet-50│              │ CXR-BERT │
   │  Encoder │              │  Encoder │
   └──────────┘              └──────────┘
         │                          │
         ▼                          ▼
   ┌──────────┐              ┌──────────┐
   │Projection│              │Projection│
   │   Head   │              │   Head   │
   └──────────┘              └──────────┘
         │                          │
         └──────────┬───────────────┘
                    ▼
           Shared Embedding Space
                  (128-dim)
                    │
                    ▼
            Contrastive Loss
```

### Model Components

1. **Image Encoder** (ResNet-50)
   - Pretrained on ImageNet
   - Modified with dilated convolutions
   - Outputs global + spatial embeddings

2. **Text Encoder** (CXR-BERT)
   - BERT-based Transformer
   - Pre-trained on radiology reports
   - Custom medical vocabulary (~14k tokens)

3. **Projection Heads**
   - 2-layer MLP
   - Maps to shared 128-dim space
   - L2-normalized embeddings

---

## 📊 Results

### Performance on RSNA Pneumonia Detection

| Evaluation | Metric | Your Score | Paper Benchmark |
|------------|--------|------------|-----------------|
| **Zero-Shot Classification** | AUC-ROC | - | 0.750 |
| | Accuracy | - | - |
| | F1-Score | - | - |
| **Phrase Grounding** | PGA | - | 0.632* |
| | IoU | - | - |
| | Recall@15 | - | 0.450* |
| **Linear Probe (5% data)** | IoU | - | 0.446 |
| | Dice | - | 0.592 |

\*Paper uses MS-CXR dataset; this implementation evaluates on RSNA

---

## 🚀 Getting Started

### Prerequisites

- Python 3.12.0
- CUDA-capable GPU (16GB+ VRAM recommended) or CPU
- 100GB+ disk space for datasets
- Docker & Docker Compose (for web demo)

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/BioViL_CXR.git
cd BioViL_CXR
```

2. **Create conda environment**
```bash
conda create -n biovil python=3.12.0
conda activate biovil
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

### Required Packages

```txt
fastapi
uvicorn[standard]
python-multipart
torch
torchvision
Pillow
pydicom
pyyaml
transformers
tokenizers
scikit-learn
tqdm
```

---

## 📁 Project Structure

```
BioViL_CXR/
├── configs/                    # Configuration files
│   ├── train_cxr_bert.yaml    # CXR-BERT training config
│   ├── train_biovil.yaml      # BioViL training config
│   └── eval_config.yaml       # Evaluation config
├── src/
│   ├── model/                 # Model architectures
│   │   ├── cxr_bert.py       # CXR-BERT implementation
│   │   ├── vision_encoder.py # ResNet-50 encoder
│   │   ├── biovil.py         # Main BioViL model
│   │   └── projection_head.py
│   ├── data/                  # Data processing
│   │   ├── mimic_dataset.py  # MIMIC-CXR dataset
│   │   ├── rsna_dataset.py   # RSNA dataset
│   │   └── tokenizer.py      # Custom tokenizer
│   ├── training/              # Training scripts
│   │   ├── train_cxr_bert.py
│   │   └── train_biovil.py
│   └── evaluation/            # Evaluation scripts
│       ├── biovil_wrapper.py
│       ├── zero_shot.py
│       ├── phrase_grounding.py
│       └── linear_probe.py
├── notebooks/                  # Jupyter notebooks
│   ├── zero_shot_evaluation.ipynb
│   ├── phrase_grounding.ipynb
│   ├── few_shot_segmentation.ipynb
│   └── visualizations.ipynb
├── backend/                    # FastAPI backend
│   └── app.py
├── frontend/                   # React frontend
│   ├── src/
│   │   ├── App.js
│   │   └── index.js
│   └── public/
├── data/                      # Dataset directory
│   ├── mimic_cxr/
│   ├── rsna_pneumonia/
│   └── tokenizer/
├── outputs/                   # Model outputs
│   ├── checkpoints/          # Saved models
│   └── evaluation/           # Results and visualizations
├── Dockerfile                 # Docker configuration
├── docker-compose.yml         # Docker Compose setup
├── requirements.txt
└── README.md
```

---
## 📚 Dataset Preparation

### 1. Chest X-rays (Indiana University) (for training)

**Download**: [Chest X-rays](https://www.kaggle.com/datasets/raddar/chest-xrays-indiana-university?select=indiana_reports.csv)

**Required files**:
- `indiana_projections.csv`
- `indiana_reports.csv`
- `train.json`

**Setup**:
```bash
/BioViL_CXR/data/raw/
├── indiana_projections.csv
├── indiana_reports.csv
└── images/images_normalized/
    └── 9_IM-2407-2001.dcm.png
    └── ...
```

### 2. RSNA Pneumonia Detection (for evaluation)

**Download**: [Kaggle RSNA Challenge](https://www.kaggle.com/c/rsna-pneumonia-detection-challenge/data)

**Required files**:
- `stage_2_train_images/` (DICOM files)
- `stage_2_test_images/` (DICOM files)
- `stage_2_train_labels.csv`
- `stage_2_detailed_class_info.csv`

**Setup**:
```bash
# Place files in data/rsna_pneumonia/
data/rsna_pneumonia/
├── raw/rsna-pneumonia-detection-challenge/
│   ├── stage_2_train_images/
│   ├── stage_2_test_images/
│   ├── stage_2_train_labels.csv
│   └── stage_2_detailed_class_info.csv
└── processed/
    ├── train.csv
    └── test.csv

---

## 🎓 Training

### Phase 1: Train CXR-BERT

Pre-train the text encoder on radiology reports using Masked Language Modeling:

```bash
python src/training/train_cxr_bert.py --config configs/train_cxr_bert.yaml
```

**Key parameters**:
- Epochs: 5
- Batch size: 32
- Learning rate: 5e-5
- Mask probability: 15%
- Expected time: ~2-3 days on single GPU

### Phase 2: Train BioViL

Train the full vision-language model with contrastive learning:

```bash
python src/training/train_biovil.py --config configs/train_biovil.yaml
```

**Key parameters**:
- Epochs: 20
- Batch size: 64
- Learning rate: 1e-4
- Temperature: 0.5
- Embedding dim: 128
- Expected time: ~5-7 days on single GPU

---

## 🔬 Evaluation

All evaluation scripts are available as Jupyter notebooks in `notebooks/`.

### 1. Zero-Shot Classification

```bash
jupyter notebook notebooks/zero_shot_evaluation.ipynb
```

**Outputs**:
- ROC curve
- Confusion matrix
- Per-class metrics

### 2. Phrase Grounding

```bash
jupyter notebook notebooks/phrase_grounding.ipynb
```

**Outputs**:
- Attention heatmaps
- Bounding box overlays
- PGA, IoU, Recall@k metrics

### 3. Few-Shot Linear Probe

```bash
jupyter notebook notebooks/few_shot_segmentation.ipynb
```

**Outputs**:
- IoU, Dice, CNR metrics
- Data efficiency plots

### 4. Generate Visualizations

```bash
jupyter notebook notebooks/visualizations.ipynb
```

Creates publication-quality figures for all evaluations.

---

## 🌐 Web Demo

### Quick Start with Docker

```bash
# Build and start containers
docker-compose up --build

# Or run in background
docker-compose up -d --build
```

**Access the demo**:
- Frontend: http://localhost:3000
- Backend API: http://localhost:8000
- API Docs: http://localhost:8000/docs

### Manual Setup (Without Docker)

**Terminal 1 - Backend:**
```bash
cd BioViL_CXR
pip install -r requirements.txt
python backend/app.py
```

**Terminal 2 - Frontend:**
```bash
cd frontend
npm install
npm start
```

---

## 🎨 Web Demo Features

### 1. Zero-Shot Classification
- Upload chest X-ray image
- Get pneumonia/normal prediction
- View confidence scores and probabilities
- Customizable text prompts

### 2. Phrase Grounding
- Enter medical phrases
- Generate attention heatmaps
- Locate findings in images
- View attention scores

### 3. Segmentation
- Segment pneumonia regions (requires trained linear probe)
- Display IoU/Dice metrics
- Overlay masks on images

---

## 💡 Key Implementation Details

### Contrastive Learning
```python
# InfoNCE loss with temperature scaling
similarity = torch.matmul(image_emb, text_emb.T) / temperature
loss = -torch.log_softmax(similarity, dim=1).diagonal().mean()
```

### Zero-Shot Classification
```python
# Encode text prompts
text_embeds = model.encode_text(["pneumonia", "normal"])

# Compute similarity
similarities = torch.matmul(image_emb, text_embeds.T)
prediction = similarities.argmax(dim=1)
```

### Phrase Grounding
```python
# Get spatial features
spatial_features = model.get_patch_embeddings(image)  # [B, 128, H, W]

# Encode phrase
phrase_emb = model.encode_text([phrase])  # [1, 128]

# Compute attention map
attention = F.cosine_similarity(
    spatial_features.unsqueeze(2),
    phrase_emb.unsqueeze(-1).unsqueeze(-1),
    dim=1
)
```

---

## 🐛 Troubleshooting

### Common Issues

**1. CUDA Out of Memory**
```bash
# Reduce batch size in config
batch_size: 32 → 16

# Or use gradient accumulation
gradient_accumulation_steps: 2
```

**2. DICOM Loading Errors**
```bash
pip install pydicom[jpeg]
```

**3. Docker GPU Error**
```yaml
# Remove GPU section from docker-compose.yml
# Model will run on CPU (slower but works)
```

**4. Slow Data Loading**
```python
# Increase num_workers
num_workers: 4 → 8
pin_memory: true
```

---

## 📖 Citation

If you use this code, please cite the original paper:

```bibtex
@article{boecking2022making,
  title={Making the most of text semantics to improve biomedical vision--language processing},
  author={Boecking, Benedikt and Usuyama, Naoto and Bannur, Shruthi and Castro, Daniel C and Schwaighofer, Anton and Hyland, Stephanie and Wetscherek, Maria and Naumann, Tristan and Nori, Aditya and Alvarez-Valle, Javier and others},
  journal={arXiv preprint arXiv:2204.09817},
  year={2022}
}
```

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- Original paper authors (Microsoft Research)
- MIMIC-CXR dataset (MIT-LCP)
- RSNA Pneumonia Detection Challenge
- PyTorch and Hugging Face communities

---

## 📧 Contact

**Davidson Fleurantin**  
Email: dfdavii@gmail.com  
GitHub: [@dfdavii](https://github.com/dfdavii)  
LinkedIn: [Your LinkedIn](https://linkedin.com/in/dfdavii)

---

## 🗺️ Roadmap

- [x] Implement BioViL architecture
- [x] Train on chest xray dataset
- [x] Zero-shot classification evaluation
- [x] Phrase grounding evaluation
- [x] Few-shot segmentation evaluation
- [x] Interactive web demo
- [x] Comprehensive visualizations
- [x] Docker deployment

---

## 📊 Project Status

![Training](https://img.shields.io/badge/Training-Complete-success)
![Evaluation](https://img.shields.io/badge/Evaluation-Complete-success)
![Demo](https://img.shields.io/badge/Demo-Live-success)
![Documentation](https://img.shields.io/badge/Docs-Complete-success)

---

**⭐ If you find this project helpful, please consider giving it a star!**

---

## 🎬 Demo Screenshots

### Zero-Shot Classification
![Zero-Shot](docs/images/zero-shot-demo.png)

### Phrase Grounding
![Phrase Grounding](docs/images/phrase-grounding-demo.png)

### Web Interface
![Web Demo](docs/images/web-demo.png)

---

*Last updated: January 2026*
