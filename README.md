# Adversarial Arabic CAPTCHA

**Academic Project — University Ferhat Abbas of Setif (Faculty of Science, Department of Informatics)**  
*Academic Year: 2026–2027 | Supervised by: Prof. Abdelouahab Moussaoui*

---

## 📖 Project Overview

Welcome to the **Adversarial Arabic CAPTCHA** (`Arabic Adversarial Text CAPTCHA`) project!

This repository contains the code, dataset generation pipeline, trained OCR/Deep Learning models, and attack evaluation scripts developed to generate Arabic text CAPTCHAs and investigate their robustness against automated recognition systems.

Unlike Latin scripts, Arabic introduces distinct recognition challenges:
- **Connected cursive writing** with position-dependent glyph forms (isolated, initial, medial, final).
- **Visually similar characters** distinguished primarily by dots (e.g., ب، ت، ث، ن، ي).
- **Diacritical marks (Tashkeel)** such as Fathah, Kasrah, Dammah, Shaddah, and Sukoon.
- **Ligatures, font variations** (*Amiri*, *Cairo*, *Noto Naskh Arabic*), and **right-to-left (RTL)** text directionality.

The project benchmarks **Tesseract OCR** (pre-trained and fine-tuned via `tesstrain`) alongside a custom **3-Stage CRNN (7-layer CNN + 2-layer BiLSTM + CTC)** trained on SARD-derived Arabic words, and evaluates model degradation under five perturbation/adversarial attacks: **Gaussian Noise**, **Rotation**, **Elastic Distortion**, **FGSM**, and **Neural Feature-Based AdaIN Style Transfer**.

---

## 👥 Group Members

| # | Name | Role | GitHub |
|---|---|---|---|
| 1 | Allama Manar Yasmine | *[Add Role]* | [GitHub Profile]((https://github.com/allamamanar30-art)) |
| 2 | Chougui Asma | *[Add Role]* | [GitHub Profile](https://github.com/asmanour341-afk) |
| 3 | Haniche Rayhana | *[Add Role]* | [GitHub Profile](https://github.com/username3) |
| 4 | Zendaoui Djoumana | *[Add Role]* | [GitHub Profile](https://github.com/zendaouidjoumana) |

---



---

## ⚙️ Installation Instructions

### 1. Prerequisites
- **Python 3.9+**
- **GPU (Recommended):** CUDA-enabled GPU (e.g., Google Colab T4) for CRNN training, FGSM, and AdaIN attacks.
- **Tesseract OCR Engine** (system dependency required by `pytesseract` and `tesstrain`):

```bash
# Ubuntu / Debian / Google Colab
sudo apt-get update
sudo apt-get install -y tesseract-ocr tesseract-ocr-ara libtesseract-dev
```

### 2. Clone the Repository

```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
```

### 3. Create a Virtual Environment & Install Dependencies

```bash
python -m venv venv
# Linux / macOS:
source venv/bin/activate
# Windows:
# venv\Scripts\activate

pip install --upgrade pip
pip install -r requirements.txt
```

---

## 🚀 Commands to Run

> **Note:** Replace the placeholder script names (`src/...`) with your actual `.py` scripts or `.ipynb` notebooks if named differently.

### 1. Generate Custom Arabic CAPTCHA Dataset (500 images, 200×70 px)
```bash
python src/generate_captcha.py --num_samples 500 --output_dir data/custom_captcha
```

### 2. Train the 3-Stage CRNN Model (on SARD-extracted words)
```bash
# Stage 1: Baseline (plain words) -> Stage 2: Diacritics -> Stage 3: Hard-word refinement
python src/train_crnn.py --stage 1 --epochs 50 --batch_size 128
python src/train_crnn.py --stage 2 --epochs 20 --batch_size 128
python src/train_crnn.py --stage 3 --epochs 12 --batch_size 128
```

### 3. Run Tesseract OCR Inference (Fine-Tuned `arabic_captcha`)
```bash
tesseract /content/dataset/test/captcha_0001.png stdout \
  --tessdata-dir /content/tesstrain/data -l arabic_captcha --oem 1 --psm 8
```
Batch evaluation across the test split:
```bash
python src/eval_tesseract.py --test_dir data/custom_captcha --psm 7
```

### 4. Evaluate CRNN & Run Perturbation / Adversarial Attacks
```bash
# Clean evaluation on 500 custom CAPTCHAs
python src/run_attacks.py --attack clean

# Classical perturbations (Gaussian Noise, Rotation, Elastic Distortion)
python src/run_attacks.py --attack gaussian --sigma 17.0
python src/run_attacks.py --attack rotation --max_angle 15
python src/run_attacks.py --attack elastic --alpha 30 --sigma 4

# Gradient-based & Neural Style Transfer attacks
python src/run_attacks.py --attack fgsm --epsilon 0.05
python src/run_attacks.py --attack adain --alpha 0.8
```

---

## 📊 Key Results Summary

| Model / Attack Configuration | Exact Word Accuracy (%) | CER (%) |
|---|---|---|
| **Tesseract** (Pre-trained `ara`) | 0.00% | 74.51% |
| **Tesseract** (Standard, normalized, `--psm 7`) | 33.80% | — |
| **Tesseract** (Fine-tuned `arabic_captcha`) | 43.14% | 19.31% |
| **CRNN (Clean, 3-Stage Final)** | **99.60%** | **0.10%** |
| CRNN + Gaussian Noise (σ = 17.0) | 29.80% | 15.05% |
| CRNN + Rotation (±10°) | 39.60% | 18.08% |
| CRNN + Elastic Distortion (α = 35) | 31.80% | 23.49% |
| CRNN + FGSM (ε = 0.05, avg across 3 fonts) | 14.50% | 33.00% |
| CRNN + Neural AdaIN (α = 0.8, all 3 fonts) | **0.00%** | **227.2%–229.4%** |

---

## 📦 Dependencies (`requirements.txt`)

All Python dependencies are listed in [`requirements.txt`](requirements.txt):
`datasets`, `pandas`, `numpy`, `Pillow`, `pytesseract`, `scikit-learn`, `matplotlib`, `seaborn`, `arabic-reshaper`, `python-bidi`, `torch`, `torchvision`, `scipy`.
