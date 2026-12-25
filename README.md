# Robust Multimodal Skin Lesion Classification Using Cross-Modal Gated Attention Fusion and Modality Dropout

[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Dataset](https://img.shields.io/badge/Dataset-HAM10000-blue)](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000)
[![Validation](https://img.shields.io/badge/CV-5--Fold%20StratifiedGroupKFold-success)](#methodology--architecture)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](#license)

A leak-free multimodal deep learning framework for automated 7-class skin lesion classification combining dermoscopic images (**EfficientNet-B3**) with patient clinical metadata (**Tabular MLP**). The architecture introduces **Cross-Modal Gated Attention Fusion** to dynamically balance visual and clinical features, **Modality Dropout** for robustness against missing metadata, and **Class-Weighted Focal Loss** to address severe class imbalance on the **HAM10000** dataset.

---

## Key Contributions
1. **Leak-Free Evaluation Protocol:** Enforces **5-Fold Stratified Group Cross-Validation (`StratifiedGroupKFold`)** grouped by unique `lesion_id` so multiple views of the same lesion never span both training and validation splits.
2. **Cross-Modal Gated Attention Fusion:** Uses 4-head cross-attention paired with a sample-adaptive gating network to dynamically weight visual ($v$) and clinical ($t$) embeddings.
3. **Modality Dropout:** Randomly drops clinical metadata ($p = 0.25$) during training to prevent over-reliance on tabular inputs and ensure strong unimodal fallback capability.
4. **Imbalance-Aware Optimization:** Replaces standard cross-entropy with **Class-Weighted Focal Loss ($\gamma = 2.0$)** alongside AdamW and Cosine Annealing LR scheduling.

---

## Dataset: HAM10000
Experiments are conducted on the **HAM10000** ("Human Against Machine with 10,000 training images") dataset:
* **Total Samples:** 10,015 RGB dermoscopic images across 7 diagnostic classes
* **Clinical Metadata Features:** `age` (57 missing entries imputed with training-fold median), `sex`, and anatomical `localization`
* **Source:** [Harvard Dataverse (DOI: 10.7910/DVN/DBW86T)](https://doi.org/10.7910/DVN/DBW86T) | [Kaggle Mirror](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000)

| Code | Diagnostic Category | Samples | Ratio (%) |
| :--- | :--- | :---: | :---: |
| `nv` | Melanocytic nevi | 6,705 | 66.95% |
| `mel` | Melanoma | 1,113 | 11.11% |
| `bkl` | Benign keratosis-like lesions | 1,099 | 10.97% |
| `bcc` | Basal cell carcinoma | 514 | 5.13% |
| `akiec` | Actinic keratoses | 327 | 3.27% |
| `vasc` | Vascular lesions | 142 | 1.42% |
| `df` | Dermatofibroma | 115 | 1.15% |
| **Total** | **7 Lesion Classes** | **10,015** | **100.00%** |

---

## Methodology & Architecture

1. **Preprocessing (Fitted Strictly on Training Folds):**
   * **Images:** Resized to $300 \times 300 \times 3$, ImageNet normalization, and online training augmentations (horizontal/vertical flips, random rotations $\pm 30^\circ$, color jitter).
   * **Metadata:** Median imputation and Z-score scaling (`StandardScaler`) for `age`; One-Hot Encoding for `sex` and `localization` (18-D input vector).
2. **Dual-Branch Feature Extraction:**
   * **Visual Encoder:** Pre-trained `EfficientNet-B3` ($1536\text{-D} \rightarrow 256\text{-D}$) with BatchNorm, GELU, and Dropout ($p=0.3$).
   * **Clinical Tabular Encoder:** 2-layer MLP ($18 \rightarrow 128 \rightarrow 256\text{-D}$) with BatchNorm, GELU, and Modality Dropout ($p=0.25$).
3. **Fusion & Classification:**
   * **Cross-Modal Attention:** $\text{Attn}(v, t) = \text{MultiHeadAttn}(Q=v, K=t, V=t)$ (4 heads, $d_{\text{model}}=256$).
   * **Adaptive Gating:** Concatenates $[v; t]$ to predict softmax weights $[w_v, w_t]$ and fuses via:
     $$z = \text{LayerNorm}(w_v \cdot v + w_t \cdot (t + \text{Attn}(v, t)))$$
   * **Classifier Head:** 2-layer MLP ($256 \rightarrow 128 \rightarrow 7$ logits).

### Hyperparameters
| Parameter | Value / Configuration |
| :--- | :--- |
| Input Image Size | $300 \times 300 \times 3$ (RGB) |
| Loss Function | Class-Weighted Focal Loss ($\gamma = 2.0$) |
| Optimizer | AdamW (`lr=3e-4`, `weight_decay=1e-2`) |
| LR Scheduler | Cosine Annealing LR ($T_{\max} = 40$) |
| Batch Size / Epochs | `32` / `40` epochs per fold |
| Cross-Validation | 5-Fold `StratifiedGroupKFold` (`lesion_id`) |

---

## Experimental Results (5-Fold Leak-Free CV)

### Overall Comparison
| Model Configuration | Epochs | Accuracy (%) | Precision (%) | Sensitivity (%) | Specificity (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Replicated Baseline (Initial Run) | 5 | 83.74 | 69.97 | 69.16 | 95.90 |
| Replicated Baseline (Full Convergence) | 50 | 84.72 | 75.26 | 70.79 | 95.78 |
| **Proposed Model (EfficientNet-B3 + Gated Fusion)** | **40** | **86.45** | **78.57** | **76.53** | **96.54** |

> **Key Improvement vs. 50-Epoch Baseline:** `+1.73%` Accuracy, `+3.31%` Precision, `+5.74%` Sensitivity, and `+0.76%` Specificity in **20% fewer epochs**.

### Fold-Wise Performance (Proposed Model — 40 Epochs)
| Partition | Accuracy (%) | Precision (%) | Sensitivity (%) | Specificity (%) |
| :--- | :---: | :---: | :---: | :---: |
| Fold 1 Best | 85.35 | 76.85 | 73.27 | 96.55 |
| Fold 2 Best | 87.93 | 81.86 | 79.40 | 96.84 |
| Fold 3 Best | 86.82 | 76.92 | 75.41 | 96.41 |
| Fold 4 Best | 85.70 | 80.23 | 77.37 | 96.43 |
| Fold 5 Best | 86.46 | 76.97 | 77.20 | 96.46 |
| **5-Fold Mean** | **86.45** | **78.57** | **76.53** | **96.54** |

---

## Reproducibility & Repositories
* **Baseline Replication Repository:** [tanzilaafrinbristy/Thesis](https://github.com/tanzilaafrinbristy/Thesis.git)
* **Proposed Model Repository:** [tanzilaafrinbristy/Multimodal-Skin-Lesion-Classification-Gated-Fusion](https://github.com/tanzilaafrinbristy/Multimodal-Skin-Lesion-Classification-Gated-Fusion.git)

### Quick Start
```bash
# Clone the repository
git clone [https://github.com/tanzilaafrinbristy/Multimodal-Skin-Lesion-Classification-Gated-Fusion.git](https://github.com/tanzilaafrinbristy/Multimodal-Skin-Lesion-Classification-Gated-Fusion.git)
cd Multimodal-Skin-Lesion-Classification-Gated-Fusion

# Install dependencies
pip install torch torchvision timm scikit-learn pandas numpy matplotlib pillow
```

1. Download the **HAM10000** dataset from Kaggle or Harvard Dataverse and place the image folders and `HAM10000_metadata.csv` in your working data directory.
2. Run the training and 5-fold cross-validation notebook in **Kaggle / Google Colab (T4 GPU recommended)**.

---

## Future Work
* **Explainable AI (XAI):** Integrate **Grad-CAM++** for dermoscopic image heatmaps and **SHAP** for clinical metadata feature importance.
* **Missing-Metadata Stress Testing:** Evaluate robustness under controlled test-time metadata drop rates (`25%`, `50%`, `75%`, `100%`).
* **External Validation:** Test cross-dataset generalization on **ISIC-2019** and additional multimodal clinical cohorts.
* **Ablation & Error Analysis:** Generate full confusion matrices, ROC/AUC curves, and component-wise ablation benchmarks.

---

## References
1. R. Panneerselvam *et al.*, "Multimodal Skin Cancer Prediction: Integrating Dermoscopic Images and Clinical Metadata with Transfer Learning," *The Open Bioinformatics Journal*, vol. 18, e18750362358444, 2025.
2. M. Tan and Q. Le, "EfficientNet: Rethinking model scaling for convolutional neural networks," in *Proc. ICML*, 2019, pp. 6105–6114.
3. P. Tschandl, C. Rosendahl, and H. Kittler, "The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions," *Scientific Data*, vol. 5, no. 1, pp. 1–9, 2018.
4. T.-Y. Lin *et al.*, "Focal loss for dense object detection," in *Proc. IEEE ICCV*, 2017, pp. 2980–2988.

---

## License
This project is released for academic and research purposes.
```
