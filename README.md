# DroneVision
AI-Powered Drone-Based Construction Monitoring using ResNet-U-Net and SSIM

An AI-powered pipeline that uses drone aerial imagery to monitor road construction
progress. The system combines a **ResNet encoder + U-Net decoder** for semantic
road segmentation with **SSIM (Structural Similarity Index)**-based change
detection to visualize construction progress between two points in time.

> **Note on provenance:** This repository is an original implementation built
> from the design and methodology described in the accompanying project report
> (*"Drone-Based Construction Monitoring"*, Vasavi College of Engineering,
> 2024–2025). It is not a copy of a pre-existing private codebase — it was
> written to realize the architecture, pipeline, and evaluation approach the
> report describes.

---

## 🚀 What it does

1. Takes two drone-captured aerial images of a construction site (e.g. Week 1
   and Week 3 of a road build).
2. Runs a brightness/contrast check to choose the best-suited segmentation
   backbone for each image.
3. Segments the road region in each image using a **ResNet34 + U-Net** hybrid
   model.
4. Compares the two segmentation masks using **SSIM** and **IoU** to quantify
   how much construction progress has occurred.
5. Outputs segmentation masks, an SSIM difference heatmap, and a progress
   summary.

---

## 🏗️ Architecture

```
 Drone Image 1 ─┐                                   ┌─► Segmentation Mask 1 ─┐
                 ├─► Brightness/Contrast Check       │                        ├─► SSIM + IoU ─► Progress %
 Drone Image 2 ─┘        │                           └─► Segmentation Mask 2 ─┘
                          ▼
                 ResNet34 Encoder ──► U-Net Decoder ──► Binary Road Mask
                 (ImageNet pretrained)   (skip connections)
```

- **Encoder:** ResNet-34 pretrained on ImageNet, used for multi-scale
  hierarchical feature extraction.
- **Decoder:** U-Net-style upsampling path with skip connections to preserve
  spatial detail and sharpen road boundaries.
- **Change detection:** scikit-image's `structural_similarity` generates a
  per-pixel similarity map; regions of low similarity correspond to new
  construction.

---

## 🧰 Tech Stack

| Purpose                  | Library / Tool          |
|---------------------------|--------------------------|
| Deep learning              | TensorFlow / Keras       |
| Image processing           | OpenCV, NumPy            |
| Change detection            | scikit-image (SSIM)      |
| Visualization              | Matplotlib               |
| Training environment        | Google Colab (GPU)       |

---

## 📁 Project Structure

```
DroneVision/
│── main.py                          # Entry point — runs the full pipeline
│── train.py                         # Trains the ResNet-U-Net segmentation model
│── predict.py                       # Standalone inference on a single image
│── dataset.py                       # Dataset loading & augmentation
│── config.py                        # Central configuration (paths, hyperparams)
│── utils.py                         # Shared helper functions
│── requirements.txt
│── LICENSE
│── .gitignore
│── README.md
│
├── backend/
│   ├── brightness.py                # Brightness/contrast analysis & routing logic
│   ├── segmentation/
│   │   ├── resnet_model.py          # ResNet encoder + prediction
│   │   ├── unet_model.py            # U-Net decoder + prediction
│   │   └── model.py                 # Combined ResNet-U-Net architecture
│   └── similarity/
│       └── ssim.py                  # SSIM + IoU comparison logic
│
├── models/                          # Saved .h5 model weights (gitignored)
├── dataset/
│   ├── images/                      # Raw aerial images
│   └── masks/                       # Ground-truth segmentation masks
├── outputs/                         # Generated masks, heatmaps (gitignored)
└── screenshots/                     # Demo screenshots for this README
```

---

## ⚙️ Installation

```bash
git clone https://github.com/<your-username>/DroneVision.git
cd DroneVision
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## ▶️ Usage

**Run the full pipeline on two images:**

```bash
python main.py --image1 dataset/images/week1.jpg --image2 dataset/images/week3.jpg
```

**Train the segmentation model from scratch:**

```bash
python train.py --epochs 50 --batch_size 8 --lr 0.001
```

**Run inference on a single image:**

```bash
python predict.py --image dataset/images/week1.jpg --output outputs/week1_mask.png
```

---

## 📊 Model Performance

Evaluated on a held-out test split of the annotated road dataset:

| Metric          | Score  |
|------------------|--------|
| IoU               | 0.89   |
| Pixel Accuracy     | 94.6%  |
| F1 Score           | 0.91   |

*(Figures reported here mirror the metrics documented in the project report;
your own training run will produce results specific to your dataset.)*

---

## 🖼️ Example Output

| Input Week 1 | Input Week 3 | SSIM Difference Map |
|---|---|---|
| `screenshots/input1.png` | `screenshots/input2.png` | `screenshots/ssim_diff.png` |

*(Add your own screenshots to the `screenshots/` folder — see
`screenshots/README.md` for exactly what to capture.)*

---

## 🔭 Future Work

- Embed GPS + timestamp metadata for automated, geotagged progress reports.
- Optimize the model for real-time inference on edge devices (Jetson Nano, etc).
- Extend to multi-class segmentation (machinery, vegetation, utilities).
- Build a live dashboard for remote monitoring and alerting.

---

## 📚 References

1. Ronneberger, O., Fischer, P., & Brox, T. (2015). *U-Net: Convolutional
   Networks for Biomedical Image Segmentation.* MICCAI.
2. He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for
   Image Recognition.* CVPR.
3. Wang, Z., Bovik, A. C., Sheikh, H. R., & Simoncelli, E. P. (2004). *Image
   Quality Assessment: From Error Visibility to Structural Similarity.* IEEE
   Transactions on Image Processing.

## 📄 License

Released under the [MIT License](LICENSE).
