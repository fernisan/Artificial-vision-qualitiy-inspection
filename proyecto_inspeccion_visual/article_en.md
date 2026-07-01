# Computer Vision for Quality Inspection: Classic OpenCV vs. Deep Learning

### When a neural network actually adds value — and when a classic algorithm is the better call

---

## Introduction

In robotics and industrial automation, one problem shows up again and again: a camera looks at a part moving along a conveyor belt, and within milliseconds it has to decide whether that part is good or defective. This is the core of any **visual quality inspection system**.

Today, the default answer for a lot of people is "just use a neural network." And in many cases that's the right call. But it isn't always the fastest, cheapest, or easiest option to maintain. In this article I compare, with a fully reproducible experiment, two ways of solving the exact same problem:

- A **classic computer vision pipeline** with OpenCV (no learning involved — just geometry and image processing).
- A **small CNN** (convolutional neural network), trained from scratch with PyTorch.

Same dataset, same problem, two different philosophies. The goal isn't to "win" with one technique, but to understand **under which conditions each one makes sense**, backed by real numbers.

## The problem: detecting defective washers

To run a controlled comparison, I generated a synthetic dataset of 800 images (128×128 px) simulating metal washers on a conveyor belt:

- **400 OK parts**: circular, no defects.
- **400 NG parts** (*not good*): each with one randomly chosen defect out of three types:
  - **Chip**: a notch on the edge, as if a piece were missing.
  - **Crack**: a line running across the part.
  - **Burr**: an irregular protrusion on the outer edge.

![Dataset samples](images_en/01_dataset_samples.png)
*Synthetically generated samples. Defects are intentionally subtle so the problem isn't trivial.*

Using a synthetic dataset (generated with OpenCV itself) has a key advantage for this kind of portfolio project: it's **100% reproducible**, doesn't depend on external datasets with questionable licenses, and lets you control exactly how hard the problem is.

## Option 1: Classic pipeline with OpenCV

The idea behind the classic approach is to "learn" nothing at all: instead, the geometric rules that define a valid part are coded explicitly.

**Implemented pipeline:**

1. Convert to grayscale + Gaussian blur.
2. Automatic thresholding with Otsu's method, to separate the part from the background.
3. Morphological cleanup (`close` + `open`) to remove noise.
4. Extract the main contour.
5. Compute two geometric metrics:
   - **Circularity**: `4π · area / perimeter²` — equals 1.0 for a perfect circle.
   - **Convexity defects**: irregularities on the edge relative to its convex hull (OpenCV's `convexityDefects`).
6. Decision rule: if circularity is above 0.90 **and** there are no significant convexity defects → OK. Otherwise → NG.

```python
def classify_part(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    _, binary = cv2.threshold(gray, 0, 255,
                               cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
    c = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(c)
    perimeter = cv2.arcLength(c, True)
    circularity = 4 * np.pi * area / (perimeter ** 2)

    hull = cv2.convexHull(c, returnPoints=False)
    defects = cv2.convexityDefects(c, hull)
    # ... count significant defects and decide OK/NG
```

The visual output of the pipeline, with the contour and computed circularity drawn on each part:

![Classic detection](images_en/02_classic_detection.png)
*Green: parts classified as OK; red: NG. The circularity value is shown on each image.*

No training data, no GPU, no black box: every decision can be explained with a geometric formula.

## Option 2: CNN trained from scratch

For the comparison, I trained a **lightweight CNN** (designed to be able to run on edge devices like a Jetson Nano or an accelerated Raspberry Pi), with this architecture:

```python
class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 16 * 16, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 2),
        )
```

- 3 convolutional blocks + 2 dense layers.
- **530,482** trainable parameters.
- Trained for 30 epochs with Adam (lr = 3·10⁻⁴), on 80% of the dataset (640 images), evaluated on the remaining 20% (160 images).

One honest detail worth sharing: on my first attempt, with `learning rate = 1e-3` and no `BatchNorm`, the model **learned nothing** — it got stuck at roughly the equivalent of "random guessing." After adjusting the learning rate and adding batch normalization, training converged normally:

![Training curve](images_en/04_training_curve.png)
*Loss evolution over the 30 training epochs.*

This kind of hyperparameter troubleshooting is, in practice, a big part of the real work of training neural networks — which is why I'm documenting it instead of hiding it.

## Results comparison

With both systems evaluated on the same test set, here are the numbers:

| Metric | Classic OpenCV | CNN (deep learning) |
|---|---|---|
| **Accuracy** | 84.4% (675/800) | 100% (160/160)* |
| **Inference time** | 0.76 ms/image | 2.31 ms/image |
| **Training time** | 0 s (not required) | ~121 s (30 epochs, CPU) |
| **Parameters to maintain** | ~4 (thresholds and rules) | 530,482 |
| **Interpretability** | High (explicit formulas) | Low (black box) |
| **Requires labeled dataset** | No | Yes (640 images) |

*\*Evaluated on 160 test images (20% of the dataset), not on all 800.*

![Comparison chart](images_en/03_comparison.png)

### Reading the results

- **The CNN wins on accuracy**, and by a clear margin: "crack"-type defects are especially hard for the geometric approach, since they barely affect the outer contour's circularity. The network, on the other hand, learns to pick up on the part's internal texture.
- **The classic pipeline wins on everything else that matters in production**: it's 3x faster at inference, doesn't need a single labeled image, doesn't require retraining if lighting stays controlled, and every decision can be explained to a quality auditor with a formula.
- The CNN's **training cost** (2 minutes on CPU for this toy case) grows quickly with larger datasets and deeper models — in a real-world scenario, we'd be talking about hours and GPUs.

## Conclusion: it's not "which is better," it's "which is better here"

This controlled experiment makes a point that shows up constantly in real industrial practice: **the right choice depends on context**, not on which technique sounds newer.

- If the defect is **geometrically obvious** (a missing chunk, an irregular shape) and lighting is controlled, a classic pipeline like the one described here can be enough — cheaper to maintain, faster, and easier to explain to a client or auditor.
- If defects are **subtle, variable, or depend more on texture/color** than on shape — like the crack in this experiment — a neural network can be the difference between a system that works and one that doesn't.
- In many real systems, the winning solution isn't even "one or the other": it's a **classic pipeline as a fast first-pass filter**, with a neural network reserved for the ambiguous cases the first one can't resolve with confidence.

At the end of the day, the question isn't which technology sounds better on a resume — it's what problem needs solving, what data is available, and what time, cost, and interpretability constraints the system has to work within.

---

## Code and reproducibility

All the code for this experiment (dataset generation, classic pipeline, CNN training, and chart generation) is available and fully reproducible with:

```bash
pip install opencv-python torch matplotlib numpy

python src/generar_dataset.py               # generates the synthetic dataset
python src/pipeline_clasico.py              # evaluates the OpenCV pipeline
python src/pipeline_deep_learning.py        # trains and evaluates the CNN
python src/generar_imagenes_articulo_en.py  # generates images/charts (English labels)
```

**Stack used:** Python · OpenCV · PyTorch · NumPy · Matplotlib

---

*This project is part of a series of technical write-ups on robotics, computer vision, and applied AI. Feel free to share thoughts or discuss the approach in the comments!*
