# Classical & Learning-Based Computer Vision: Four Challenges and a CNN Capstone

A hands-on computer vision project exploring four fundamental problems—**edge detection, image super-resolution, cell counting, and color constancy**—through classical image-processing methods, quantitative evaluation, and comparisons with modern deep-learning approaches.

The project culminates in a **CNN-based edge detector** trained on image-derived feature maps and evaluated against a Sobel baseline on BSDS500.

---

## Overview

The central goal of this project was to understand how computer vision problems can be approached from first principles, implement solutions, and evaluate them using task-appropriate metrics.

The project is organized into four challenges and one capstone:

| # | Challenge | Dataset / evaluation data | Main metric |
|---|---|---|---|
| 1 | Edge and boundary detection | BSDS500 | Boundary F-score (ODS-style) |
| 2 | Single-image super-resolution | BSDS500 image samples | PSNR and SSIM |
| 3 | Cell counting and segmentation | BBBC005-style synthetic cell images | Count error and Dice |
| 4 | Color constancy (illuminant estimation) | Image samples with generated illuminants | Angular error |
| C | CNN edge-detection capstone | Processed BSDS500 | Boundary F-score |

Each challenge follows the same experimental approach:

1. Implement a method and establish a classical baseline.
2. Evaluate both using a consistent metric.
3. Compare the result with a modern learned method where applicable.
4. Investigate an improvement, document its limitations, and reflect on the outcome.

The emphasis is on **experimentation and measurable results**, rather than simply calling high-level library functions.

## Highlights

- Implemented classical image-processing pipelines for four core computer vision tasks.
- Developed a frequency-domain cue for boundary detection.
- Combined iterative back-projection with edge-aware guidance for super-resolution.
- Used distance-transform-based seed detection to separate touching cell regions.
- Improved gray-edge illuminant estimation with an FFT-based approach.
- Built a CNN edge detector using image-derived feature maps and pixel-wise supervision.
- Compared methods quantitatively against classical and deep-learning baselines.

---

## 1. Edge and Boundary Detection

**Dataset:** BSDS500  
**Metric:** ODS-style boundary F-score  
**Baseline:** Sobel edge detector

The first challenge focuses on detecting meaningful object boundaries in natural images. A simple gradient operator can respond strongly to texture and illumination changes, so the project explores richer local cues.

### Classical approach

The initial method uses local image cues extracted with oriented half-disk masks. The feature maps are combined by a logistic boundary classifier to produce a boundary-probability map.

The explored cues include:

- Brightness differences
- Color differences
- Texture differences
- Oriented frequency information

### Frequency-domain improvement

The main innovation was to introduce a **Fourier-based cue**. The idea is to compare the frequency structure on opposite sides of a candidate boundary, helping identify transitions that may not be obvious from brightness or color alone.

The evaluation on the bundled BSDS500 samples reported:

| Method | Mean boundary F-score |
|---|---:|
| Sobel baseline | 0.090 |
| Classical method with frequency cue | 0.113 |
| Deep-learning comparison | 0.128 |

The frequency-enhanced classical method improved over Sobel, while the deep model achieved a higher score in this experiment.

---

## 2. Single-Image Super-Resolution

**Dataset:** BSDS500 image samples  
**Metrics:** PSNR and SSIM  
**Baseline:** Bicubic interpolation

The second challenge investigates how to reconstruct a higher-resolution image from a lower-resolution input.

### Proposed method: Iterative Back-Projection with Edge-Guided Anti-Smoothing

The method combines two ideas:

1. **Iterative back-projection (IBP):** repeatedly corrects the high-resolution estimate according to the difference between the observed low-resolution image and a downsampled version of the current estimate.
2. **Edge-aware guidance:** uses the edge-probability map from the boundary detector to control smoothing. Smoothing is allowed more freely in relatively smooth regions and reduced near likely boundaries.

This design aims to preserve important edges while maintaining reconstruction consistency.

### Results

The notebook reports results over 10 images at two upscaling factors:

| Scale | Method | PSNR | SSIM |
|---|---|---:|---:|
| ×2 | Bicubic | 26.28 dB | 0.761 |
| ×2 | Proposed method | 26.28 dB | 0.766 |
| ×4 | Bicubic | 24.99 dB | 0.641 |
| ×4 | Proposed method | 25.16 dB | 0.647 |

At ×2, SSIM improved while average PSNR was effectively unchanged. At ×4, the proposed method improved both metrics.

The notebook also compares pretrained super-resolution models, including FSRCNN and EDSR. One important experimental observation was that the degradation procedure used to create low-resolution inputs affects the comparison: the notebook used BOX downsampling, while the pretrained FSRCNN model was trained with bicubic degradation.

**Limitation:** edge-aware correction is not universally beneficial. On very smooth regions, bicubic interpolation can produce more stable results, and the PSNR/SSIM trade-off depends on the method's hyperparameters.

---

## 3. Cell Counting and Segmentation

**Evaluation data:** BBBC005-style synthetic fluorescence images  
**Metrics:** Absolute count error and Dice coefficient  
**Baseline:** Otsu thresholding followed by connected-component counting

This challenge addresses the problem of counting cells when blur and overlap cause neighboring objects to merge into a single foreground component.

### Proposed method: Otsu Thresholding + Distance-Based Seed Detection

The pipeline first applies Otsu thresholding to obtain a foreground mask. It then uses the distance transform to identify local maxima inside foreground regions.

The intuition is that pixels farthest from the background are likely to lie near the centers of individual cells. These local maxima are treated as seeds, helping distinguish cells that would otherwise be merged into one connected component.

### Results

The notebook's blur-sweep evaluation reported:

| Method | Mean absolute count error |
|---|---:|
| Otsu + connected components | 42.2 |
| Proposed Otsu + seed detection | 13.8 |
| StarDist comparison | 9.2 |

The proposed method substantially reduced counting error compared with the Otsu baseline.

However, the segmentation-mask quality remained a limitation. The seed locations could provide a good estimate of the number of cells, while the subsequent expansion did not always recover their full shapes. This distinction is important: accurate object-center detection does not necessarily imply accurate instance segmentation.

---

## 4. Color Constancy

**Evaluation:** images with illuminant variation  
**Metric:** Angular error in degrees  
**Baseline:** Gray-world assumption

Color constancy aims to estimate the scene illuminant so that image colors are less affected by lighting conditions.

### Proposed method: Gray-Edge with FFT-Based Improvement

The experiments compare:

- **Gray-world:** assumes that the average scene reflectance is gray.
- **Gray-edge:** estimates illumination using image derivatives.
- **Improved gray-edge with FFT:** introduces frequency-domain processing into the derivative-based estimation pipeline.

The motivation for the FFT-based improvement is to support smoothing and differentiation while emphasizing sharper transitions and reducing the influence of smooth intensity variations.

### Results

| Method | Mean angular error | Median angular error |
|---|---:|---:|
| Gray-world | 6.55° | 6.02° |
| Gray-edge | 3.62° | 3.37° |
| Improved gray-edge + FFT | **3.40°** | **3.25°** |

Lower angular error is better. The FFT-enhanced method achieved the best result among the three approaches in the reported experiment.

---

## 5. Capstone: CNN-Based Edge Detection

The capstone extends the edge-detection work by using a convolutional neural network to learn how image-derived features relate to ground-truth boundaries.

### Main idea

Instead of treating each pixel's features independently, the model uses a CNN to preserve the two-dimensional spatial structure of the input and learn local patterns such as edges, corners, and texture transitions.

Potential input features explored in the project include:

- Sobel horizontal and vertical responses
- Gradient magnitude and direction
- Laplacian of Gaussian (LoG)
- Multi-scale information
- Local statistics and texture descriptors
- Frequency-domain information

The implementation uses a selected subset of features to keep the model manageable.

### Training pipeline

The documented training setup includes:

- Processed BSDS500 samples and corresponding edge masks
- Fixed-size input feature maps and target masks
- A fully convolutional network that predicts a pixel-wise edge map
- `BCEWithLogitsLoss` for binary pixel-wise supervision
- Mini-batch training with a `DataLoader`
- GPU support when available
- Checkpoint saving and loading, including training resumption
- Validation support and learning-rate scheduling with `ReduceLROnPlateau`
- Optional positive-class weighting to help address edge-pixel imbalance

### Result

The reported mean boundary F-score comparison was:

| Method | Mean boundary F-score |
|---|---:|
| Sobel baseline | 0.060 |
| CNN-based capstone | **0.088** |

The CNN improved the reported mean score over the Sobel baseline.

---

## Datasets

The notebook is designed to run with bundled sample data and includes synthetic fallbacks for some tasks.

- **BSDS500:** natural images and human-annotated boundary maps for edge detection. The notebook reports 69 bundled sample images in its data-status output.
- **BBBC005-style synthetic data:** generated fluorescence-like cell images with controllable blur, clustering, and noise. This generator keeps the counting experiment available without requiring the full dataset.
- **Optional full datasets:** the notebook contains challenge-specific instructions for obtaining additional data.

The exact dataset availability depends on the contents of the repository's `data/` directory. If the BSDS samples are absent, the provided loaders can fall back to synthetic examples for supported workflows.

---

## Tech Stack

The project uses Python and scientific-computing tools, including:

- **NumPy** — numerical operations and classical image-processing methods
- **Matplotlib** — visualization
- **Pillow (PIL)** — image loading and resizing
- **SciPy** — scientific utilities, filtering, distance transforms, and MATLAB-file loading
- **PyTorch** — CNN training in the capstone
- **OpenCV** — optional deep-learning super-resolution comparisons and image-processing utilities

Some dependencies are optional depending on which notebook sections you run. The notebook's provided infrastructure checks for Pillow and SciPy and includes fallbacks for some operations.

---

## Running the Project

The main deliverable is a Jupyter notebook. To explore the project:

1. Clone or download this repository.
2. Install the dependencies required by the notebook sections you intend to run.
3. Make sure the expected data files are placed under the `data/` directory.
4. Open the notebook in Jupyter Notebook, JupyterLab, or Google Colab.
5. Run the notebook from top to bottom.

The notebook uses a fixed random seed (`SEED = 7`) for reproducibility. It is designed to support **Restart & Run All** using the bundled sample data, with optional full datasets available for extended experiments.

### Basic environment setup

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install numpy matplotlib pillow scipy jupyter
```

For the CNN capstone, install a PyTorch build suitable for your hardware. For optional OpenCV-based comparisons, install:

```bash
python -m pip install opencv-contrib-python
```

The notebook may use additional packages for optional pretrained-model comparisons. Install those only when running the corresponding sections.

> **Note:** The uploaded notebook documents the project workflow, but it does not establish a complete, verified dependency lockfile or a definitive repository directory tree. Adjust the installation commands and data paths to match the files you publish.

---

## Repository Structure

A possible organization for publishing the project is:

```text
.
├── README.md
├── notebooks/
│   └── computer_vision_project.ipynb
├── Task1.py
├── Task1_improved.py
├── Task3.py
├── data/
│   └── bsds/
│       ├── images/
│       └── gt/
├── models/
│   └── ...                  # Optional pretrained model files
└── results/
    └── ...                  # Optional figures and evaluation outputs
```

This is an illustrative layout, not a verified listing of the original project files. Update it to reflect the actual files and folders in your GitHub repository.

---

## Notes and Limitations

- Reported metrics are the results recorded in the project notebook; they should be interpreted in the context of the specific samples, preprocessing, and evaluation setup used.
- The cell-counting experiment uses a synthetic BBBC005-style generator in the bundled workflow. It should not be presented as a full evaluation on the official BBBC005 dataset.
- The super-resolution results depend on the downsampling/degradation process. A mismatch between training degradation and test degradation can affect pretrained-model comparisons.
- The classical cell-counting method estimates object centers more reliably than it reconstructs complete cell shapes.
- The CNN capstone's reported score is a project result, not a claim of state-of-the-art performance.
- Some pretrained models and full datasets are optional and may require separate downloads.

## Acknowledgements

This project was developed as a course project in the fundamentals of computer vision. It draws on established ideas in classical image processing and compares them with modern learned approaches. Relevant external methods and papers should be cited in the corresponding notebook sections.

---

*If you use or build on this project, please cite the original methods and datasets where appropriate.*
