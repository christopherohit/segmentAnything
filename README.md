# segmentAnything

<p align="left">
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white" alt="OpenCV" />
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white" alt="scikit-learn" />
</p>

Object segmentation and small-object counting experiments built on Meta AI's **Segment Anything Model (SAM)**, combined with reflection removal preprocessing and a handcrafted K-Means + contour counting baseline.

---

## Pipeline Overview

```mermaid
flowchart LR
    A["Input Images<br/>(data-test/)"] --> B["Reflection Removal<br/>(FastReflectionRemoval)"]
    B --> C["SAM Mask Generation<br/>(automatic_segment.py)"]
    B --> D["K-Means Clustering<br/>(segment_handcraft.py)"]
    C --> E["Area Filtering &amp; Mask Overlay<br/>(output_mask.png / output_point.jpg)"]
    D --> F["Contour Detection &amp; Counting<br/>(countDiamond / counted.jpg)"]
```

---

## Key Scripts & Features

- **Automatic SAM Segmentation (`segment-anything/automatic_segment.py`)**:
  - Loads `segment_anything` (`sam_model_registry`, `SamAutomaticMaskGenerator`, `SamPredictor`) with PyTorch / CUDA detection.
  - Filters generated segmentation masks by pixel area thresholds and overlays mask regions and center-point coordinates onto the output image.
- **Handcrafted K-Means & Contour Baseline (`segment-anything/segment_handcraft.py`)**:
  - Applies `FastReflectionRemoval` preprocessing followed by `sklearn.cluster.KMeans` pixel clustering (`segmentbaseKMeans`).
  - Extracts external OpenCV contours and draws bounding boxes within configurable area bounds (`countDiamond`).

---

## Repository Structure

```text
segmentAnything/
├── data-test/                     # Test input images (thumbnail_IMG_3806.jpg – 3811.jpg)
├── segment-anything/
│   ├── automatic_segment.py       # SAM automatic mask generation & area-filtered overlay
│   ├── segment_handcraft.py       # Reflection removal + K-Means + OpenCV contour counting
│   ├── segment_anything/          # Core SAM model registry, predictors & utilities
│   ├── scripts/                   # Helper scripts
│   ├── output/                    # Output directory
│   ├── setup.py / setup.cfg       # Package configuration
│   └── *.jpg / *.png              # Sample intermediate & output visualizations
├── get-pip.py
└── README.md
```

---

## Setup & Usage

1. Clone the repository and install the local `segment-anything` package along with required computer vision dependencies (`torch`, `torchvision`, `opencv-python`, `scikit-learn`, `matplotlib`, `tqdm`, `frr`):

```bash
git clone https://github.com/christopherohit/segmentAnything.git
cd segmentAnything/segment-anything
pip install -e .
```

2. Run either the SAM automatic segmentation script or the handcrafted K-Means + contour baseline inside `segment-anything/`:

```bash
python automatic_segment.py --help
python segment_handcraft.py
```
