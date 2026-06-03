# Divar Image Classifier

**End-to-End CNN from Scratch | 70% Accuracy on Real-World Noisy Data**

A complete deep learning solution for classifying Divar (Iran's leading classified ads platform) product images into 11 categories. Built from scratch without pre-trained models, this project handles real-world challenges: imbalanced data, noisy labels, and low-quality user-uploaded images.

---

## The Problem

Divar users upload millions of product images daily. These images come with three major challenges:

1. **Imbalanced Classes** — Some categories (perfume, 206) have 1000+ samples, others (horse, sheep) have only 500
2. **Noisy Labels** — Web-crawled data means fish food in the "fish" folder, random cars in the "206" folder
3. **Poor Quality** — Low resolution, bad lighting, blurry shots from phone cameras

A standard CNN trained on raw data achieved only **47% accuracy**.

---

## What I Built

A complete image classification system with:

- **Custom 4-layer CNN** (Conv → BN → ReLU → MaxPool)
- **Smart Augmentation Pipeline** (stronger augmentation for weak classes)
- **Class Weighting + Oversampling** for imbalanced data
- **Custom DataGenerator** (loads images on-the-fly, memory efficient)
- **Streamlit UI** with glass morphism design
- **Singleton Predictor** (model loads once, reusable)

---

## Results

| Metric | Value |
|--------|-------|
| Baseline Accuracy | 47.21% |
| Final Test Accuracy | **70.18%** |
| Improvement | **+23%** |
| Best Validation | 67.49% |

### Per-Class Performance

| Class | Accuracy |
|-------|----------|
| perfume | 99.34% |
| 206 | 91.51% |
| labtop | 88.15% |
| carpet | 85.52% |
| cellphone | 74.59% |
| cat | 57.14% |
| bird | 57.03% |
| horse | 55.84% |
| sheap | 54.02% |
| fish | 51.06% |
| dog | 33.65% |

The only remaining challenge is "dog" — visually similar to white cats and horses in low-resolution images.

---

## Technical Deep Dive

### Architecture

Input (128×128×3)
↓
Conv2D(32) → BatchNormalization → ReLU → MaxPool
↓
Conv2D(64) → BatchNormalization → ReLU → MaxPool
↓
Conv2D(128) → BatchNormalization → ReLU → MaxPool
↓
Conv2D(256) → BatchNormalization → ReLU → MaxPool
↓
Flatten → Dense(256) → Dropout(0.5) → Dense(11)


### Why This Works

**Conv → BN → ReLU → MaxPool** (not Conv → MaxPool → BN → ReLU)
- BatchNorm before activation stabilizes training
- MaxPool after activation preserves spatial information

### Data Pipeline
Original Data (11,957 images)
↓
Stratified Split (70/15/15)
↓
Oversampling for weak classes [+1,757 images]
↓
On-the-fly Augmentation
↓
Custom DataGenerator (memory efficient)


### Smart Augmentation Strategy

| Class Type | Augmentation Strength | Chance |
|------------|---------------------|--------|
| Weak (cat, horse, fish, sheap) | Stronger (wider ranges) | 70% |
| Strong (perfume, 206, carpet) | Standard | 50% |

**Weak class augmentations:**
- Rotation: ±25° (vs ±15°)
- Brightness: 0.5-1.5 (vs 0.6-1.4)
- Shift: ±15px (vs ±10px)
- Noise: 0.02-0.08 (vs 0.01-0.05)


---

## How to Run

### 1. Clone & Install

```bash
git clone https://github.com/AmirZayrex/DivarImageClassifier.git
cd DivarImageClassifier
pip install -r requirements.txt

2. Run the App
macOS: Double-click run.command
Windows: Double-click run.bat

Or manually:
streamlit run ui/app.py

3. Use the UI

1-Upload an image (JPG, PNG, JPEG)
2-View top predictions with confidence scores
3-Adjust settings (number of predictions, confidence threshold)

What I Learned

From 47% to 70% — a 23% improvement

1-Order Matters
Conv → BN → ReLU → MaxPool works. Conv → MaxPool → BN → ReLU doesn't.

2-Real Data is Ugly
Web-crawled datasets have noise. Your model must handle it.

3-Class Weighting is Powerful
One line of code (class_weight='balanced') improved horse from 0% to 62%.

4-Oversampling + Augmentation Together
They complement each other. Don't choose one — use both.

5- Memory Management Matters
Custom Sequence data generator saved 5GB+ of RAM.


Limitations & Future Work

Dog class still weak (33.65%) — visually similar to white cats/horses
Resolution constraint — 128×128 loses fine details; 224×224 could improve accuracy
No pre-trained models — Transfer learning (MobileNetV2) could push accuracy to 75%+
Binary classification for dog — might be easier than multi-class
License

MIT — feel free to use, learn, and improve.

Connect with Me
LinkedIn: www.linkedin.com/in/amir-amirjani-b2bb3233a | GitHub: https://github.com/AmirZayrex | Telegram: @amirzayrex1

Built with TensorFlow, OpenCV, Streamlit.
20+ hours of debugging, 15+ experiments, one working model.

If you're dealing with imbalanced, noisy image data — this project might help.