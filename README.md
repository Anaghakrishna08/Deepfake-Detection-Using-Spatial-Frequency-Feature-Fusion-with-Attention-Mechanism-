# Deepfake Detection Using Spatial–Frequency Feature Fusion with Attention Mechanism

Deepfake technology uses AI to manipulate facial images and videos, making it increasingly difficult to distinguish genuine from synthetic content — with risks ranging from misinformation to identity misuse and fraud. This project is a deep learning-based deepfake detection system that combines information from both the **spatial domain** and the **frequency domain**, rather than relying only on visible RGB information, and pairs its predictions with visual explanations.

## Approach

### Spatial Feature Extraction
A pretrained **EfficientNet-B0** processes the input facial image in RGB and captures facial textures, edges/contours, skin details, facial structure, and local inconsistencies caused by manipulation. This branch outputs a **1280-dimensional** feature vector.

### Frequency-Domain Feature Extraction
Deepfake generation often introduces subtle artifacts that aren't easily visible spatially but show up in the frequency domain. The input image is transformed with a **Fast Fourier Transform (FFT)**, and a custom **Frequency CNN** processes this representation to extract a **64-dimensional** feature vector capturing high-frequency artifacts, texture inconsistencies, compression abnormalities, and other synthetic generation patterns.

### Attention-Based Feature Fusion
Since the relative importance of spatial vs. frequency evidence varies per image (some fakes are visually obvious, others only show frequency-domain artifacts), an **attention module** dynamically weights and combines the two feature streams:

```
Fused Feature = Spatial Attention Weight × Spatial Features
              + Frequency Attention Weight × Frequency Features
```

### Classification
```
1280-dim fused feature
        ↓
Linear Layer: 1280 → 256
        ↓
ReLU Activation
        ↓
Dropout (0.3)
        ↓
Linear Layer: 256 → 2
        ↓
Real / Fake   (0 = Real, 1 = Fake)
```

### Explainability with Grad-CAM++
To avoid a black-box system, **Grad-CAM++** is applied to the EfficientNet spatial branch's last convolutional layer, producing heatmaps that highlight which regions (eyes, mouth, facial boundaries, skin texture, hair, blending artifacts, etc.) most influenced each prediction.

## Overall Workflow

```
Input Facial Image
        │
   ┌────┴────┐
   ▼         ▼
RGB Image   FFT Transformation
   │         │
   ▼         ▼
EfficientNet-B0   Frequency CNN
   │         │
   ▼         ▼
Spatial Features   Frequency Features
   └────┬────┘
        ▼
Attention-Based Fusion
        ▼
Fused Feature Vector
        ▼
Fully Connected Classifier
        ▼
     Real / Fake
        ▼
 Grad-CAM++ Explanation
```

## Dataset

Trained and evaluated on a preprocessed version of the **Celeb-DF** dataset:

| Split      | Images |
|------------|-------:|
| Training   | 45,766 |
| Validation | 13,075 |
| Testing    |  6,540 |

## Results

| Metric    | Score  |
|-----------|-------:|
| Accuracy  | 96.61% |
| Precision | 96.41% |
| Recall    | 99.24% |
| F1-Score  | 97.80% |

The high recall means the model catches a very high proportion of fake images, while the strong F1-score reflects a good precision/recall balance.

## Main Contribution

1. Spatial-domain feature extraction using EfficientNet-B0
2. Frequency-domain feature extraction using FFT and a custom CNN
3. Attention-based adaptive feature fusion
4. Explainable deepfake detection using Grad-CAM++

By combining visible facial information with hidden frequency-domain patterns, this approach provides a more comprehensive representation for deepfake detection than RGB-only models.

## Repository contents

- `deepfake-detection-fusion-model.ipynb` — full notebook: data loading, model definition, training, evaluation, and Grad-CAM++ visualization.
- `requirements.txt` — Python dependencies.

## Setup

```bash
pip install -r requirements.txt
```

Then open and run `deepfake-detection-fusion-model.ipynb` in Jupyter or your notebook environment of choice.

## Notes

- Developed and originally run on a Kaggle/Colab-style notebook environment.
- Dataset paths in the notebook will need to be updated to match your local/cloud data location before rerunning.
