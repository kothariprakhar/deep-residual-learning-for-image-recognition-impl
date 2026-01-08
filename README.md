# Deep Residual Learning for Image Recognition

Deeper neural networks are more difficult to train. We present a residual learning framework to ease the training of networks that are substantially deeper than those used previously. We explicitly reformulate the layers as learning residual functions with reference to the layer inputs, instead of learning unreferenced functions. We provide comprehensive empirical evidence showing that these residual networks are easier to optimize, and can gain accuracy from considerably increased depth. On the ImageNet dataset we evaluate residual nets with a depth of up to 152 layers---8x deeper than VGG nets but still having lower complexity. An ensemble of these residual nets achieves 3.57% error on the ImageNet test set. This result won the 1st place on the ILSVRC 2015 classification task. We also present analysis on CIFAR-10 with 100 and 1000 layers.   The depth of representations is of central importance for many visual recognition tasks. Solely due to our extremely deep representations, we obtain a 28% relative improvement on the COCO object detection dataset. Deep residual nets are foundations of our submissions to ILSVRC & COCO 2015 competitions, where we also won the 1st places on the tasks of ImageNet detection, ImageNet localization, COCO detection, and COCO segmentation.

## Implementation Details

# Deep Residual Learning: Implementation & Walkthrough

This implementation demonstrates the core logic of the groundbreaking paper **"Deep Residual Learning for Image Recognition" (He et al., 2015)**. The code focuses on reproducing the ResNet architecture specifically tuned for the CIFAR-10 dataset (as detailed in Section 4.2 of the paper), providing a lightweight yet mathematically faithful proxy for the massive ImageNet models.

### 1. The Core Problem: Degradation
Before ResNet, training very deep neural networks was notoriously difficult. Intuitively, adding more layers should improve performance. However, researchers observed the **degradation problem**: as network depth increased, accuracy saturated and then degraded rapidly. This was not overfitting (training error also increased), but an optimization difficulty.

### 2. The Solution: Residual Learning
The authors introduced the concept of **Residual Learning**. Instead of trying to learn the desired underlying mapping $H(x)$ directly, they reformulated the layers to learn a residual function:

$$
F(x) = H(x) - x
$$

Therefore, the original mapping becomes:

$$
H(x) = F(x) + x
$$

In the code, this is implemented inside the `BasicBlock` class:

```python
# From the BasicBlock.forward method:
out = self.conv2(out) ... # This calculates F(x)
out += self.shortcut(x)   # This adds x (Identity)
```

**Why this works:**
1.  **Identity Mapping:** If the optimal function is the identity mapping (i.e., the deeper layers are unnecessary), the solver can simply drive the weights of $F(x)$ to zero. It is much easier to push residuals to zero than to learn an identity transformation from scratch.
2.  **Gradient Flow:** The shortcut connection acts as a "gradient superhighway," allowing gradients to backpropagate through the network without vanishing, enabling the training of networks with 100+ layers.

### 3. Architecture Details

#### The Basic Block
Implemented in `BasicBlock`, this consists of two $3\times3$ convolutions. 
- **Input:** $x$
- **Path A (Weights):** Conv $\to$ BN $\to$ ReLU $\to$ Conv $\to$ BN
- **Path B (Shortcut):** Identity (or $1\times1$ Conv if dimensions change)
- **Output:** ReLU(Path A + Path B)

#### Dimensionality Matching
The operation $F(x) + x$ requires dimensions to match. When the spatial size decreases (stride=2) or channels increase, the paper uses a $1\times1$ convolution with stride 2 on the shortcut path to match dimensions. This is handled in the `__init__` of the `BasicBlock`:

```python
if stride != 1 or in_planes != self.expansion * planes:
    self.shortcut = nn.Sequential(
        nn.Conv2d(..., kernel_size=1, stride=stride, ...)
    )
```

#### ResNet-20 for CIFAR-10
The paper defines specific architectures for ImageNet (ResNet-50/101/152 using Bottleneck blocks) and CIFAR-10 (ResNet-20/32/44 using Basic blocks). The code implements the CIFAR-10 version:
1.  **Initial Layer:** $3\times3$ conv (ImageNet uses $7\times7$ + MaxPool, which is too aggressive for small CIFAR images).
2.  **Stages:** 3 stages of layers with feature map sizes 32, 16, and 8.
3.  **Layers:** For ResNet-20, $n=3$, resulting in $6n + 2 = 20$ layers.

### 4. Data Strategy
We utilize **CIFAR-10**, a standard dataset for benchmarking computer vision models and explicitly used in the ResNet paper. 
- **Augmentation:** As per the paper, we use Random Crop (padding 4) and Horizontal Flip. This forces the model to learn robust features.
- **Normalization:** We normalize using CIFAR-10 specific mean and std deviations.

### 5. Running the Model
The training loop uses standard SGD with Momentum (0.9), following the paper's optimizer choice. `Kaiming Normal` initialization is used for the weights, which is crucial for the convergence of deep ReLU networks (introduced by the same author, He et al., in a previous paper).

## Verification & Testing

The code provides a solid implementation of ResNet-20 specifically tailored for the CIFAR-10 dataset, closely adhering to the architecture described in the original ResNet paper (He et al., 2016).

**Strengths:**
1.  **Architecture Correctness:** The implementation correctly distinguishes between the ImageNet ResNet (7x7 input conv, stride 2) and the CIFAR-10 variant (3x3 input conv, stride 1). It correctly implements the 6n+2 layer structure with n=3 for ResNet-20.
2.  **Residual Block Logic:** The `BasicBlock` correctly implements the original V1 Residual Block logic (Conv -> BN -> ReLU -> Conv -> BN -> Add -> ReLU). It handles the shortcut connection correctly using Option B (1x1 projection) when dimensions or strides change.
3.  **Best Practices:** Uses `bias=False` for convolutions immediately followed by Batch Normalization, which is computationally efficient. Kaiming initialization is applied correctly.

**Minor Limitations (Not Bugs):**
1.  **Hardcoded Pooling:** `out = F.avg_pool2d(out, 8)` assumes the input image size is strictly 32x32 (resulting in an 8x8 feature map). If used on larger images, this line would produce spatial outputs larger than 1x1, causing a shape mismatch in the subsequent linear layer. Using `F.adaptive_avg_pool2d(out, (1, 1))` would be more robust to varying input resolutions.
2.  **Hardcoded Scheduler:** The learning rate scheduler uses a simplified step decay compared to the specific iteration-based decay mentioned in the paper, but this is acceptable for a demonstration implementation.

**Verdict:** The code is valid, functional, and correctly interprets the paper's specific configurations for CIFAR-10.