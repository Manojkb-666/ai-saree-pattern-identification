# Dual-View ConvNeXt Architecture Specification

## 1. Mathematical Formulation

Let $x_{\text{rgb}} \in \mathbb{R}^{B \times 3 \times H \times W}$ denote a batch of RGB saree images, and $x_{\text{gray}} \in \mathbb{R}^{B \times 3 \times H \times W}$ denote the paired 3-channel grayscale representation computed via ITU-R BT.601-7 luminance conversion:
$$Y = 0.299 \cdot R + 0.587 \cdot G + 0.114 \cdot B$$

### Step 1: Siamese Feature Encoding
A single shared ConvNeXt-Tiny backbone parameterized by weights $\theta_{\text{enc}}$ encodes both views independently:
$$f_{\text{rgb}} = \text{Encoder}(x_{\text{rgb}}; \theta_{\text{enc}}) \in \mathbb{R}^{B \times 768}$$
$$f_{\text{gray}} = \text{Encoder}(x_{\text{gray}}; \theta_{\text{enc}}) \in \mathbb{R}^{B \times 768}$$

By sharing weights across both views, the network is constrained to extract representations that remain coherent regardless of chromatic information.

### Step 2: Metric Learning Projection Head
A shared multi-layer perceptron (MLP) parameterized by $\theta_{\text{proj}}$ projects features from $\mathbb{R}^{768}$ down to an intermediate dimension $\mathbb{R}^{512}$, applies Batch Normalization, GELU non-linearity, and Dropout ($p=0.1$), followed by a linear projection to $d=128$:
$$p_{\text{rgb}} = \text{MLP}(f_{\text{rgb}}; \theta_{\text{proj}}) \in \mathbb{R}^{B \times 128}$$
$$p_{\text{gray}} = \text{MLP}(f_{\text{gray}}; \theta_{\text{proj}}) \in \mathbb{R}^{B \times 128}$$

Embeddings are mapped onto the unit hypersphere $\mathbb{S}^{127}$ via $L_2$ normalization:
$$z_{\text{rgb}} = \frac{p_{\text{rgb}}}{\|p_{\text{rgb}}\|_2} \in \mathbb{S}^{127}, \quad z_{\text{gray}} = \frac{p_{\text{gray}}}{\|p_{\text{gray}}\|_2} \in \mathbb{S}^{127}$$

### Step 3: Symmetrical Cross-View Fusion
At inference time or when evaluating multimodal representations, the fused representation combines the chromatic context of the RGB branch with the invariant structural geometry of the grayscale branch:
$$z_{\text{fused}} = \frac{z_{\text{rgb}} + z_{\text{gray}}}{\|z_{\text{rgb}} + z_{\text{gray}}\|_2} \in \mathbb{S}^{127}$$

### Step 4: Auxiliary Multi-Task Classification
To preserve semantic weave-family context without polluting the metric space, an auxiliary linear head predicts the weave category from the RGB backbone features:
$$\hat{y}_{\text{class}} = W_{\text{cls}} f_{\text{rgb}} + b_{\text{cls}} \in \mathbb{R}^{B \times N_{\text{classes}}}$$

---

## 2. Parameter Budget & Model Sizing

| Component | Layer Specification | Output Dimension | Trainable Parameters |
|---|---|---|---|
| **Backbone** | `convnext_tiny` (timm ImageNet-1k) | $\mathbb{R}^{B \times 768}$ | 27,820,128 |
| **Projector Linear 1** | $\text{Linear}(768, 512)$ | $\mathbb{R}^{B \times 512}$ | 393,216 |
| **Projector BN** | $\text{BatchNorm1d}(512)$ | $\mathbb{R}^{B \times 512}$ | 1,024 |
| **Projector Linear 2** | $\text{Linear}(512, 128)$ | $\mathbb{R}^{B \times 128}$ | 65,664 |
| **Auxiliary Classifier** | $\text{Linear}(768, 5)$ | $\mathbb{R}^{B \times 5}$ | 3,845 |
| **Total Model** | | | **28,283,877 (~28.3M)** |

- Checkpoint size (FP32 weights): **~108 MB**
- Inference embedding footprint: **128 floats = 512 bytes per saree** (2,000 sarees = 1.0 MB in FAISS index)
