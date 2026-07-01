# Computer Vision for Quality Inspection: Classic OpenCV vs. Deep Learning

Experimental comparison between a classic computer vision pipeline (OpenCV) and a CNN trained from scratch (PyTorch) to detect defects in industrial parts, using a synthetic dataset.

📄 **Full analysis:** [English version (`article_en.md`)](./article_en.md) · [Versión en español (`articulo.md`)](./articulo.md)

## Results

| Metric | Classic OpenCV | CNN |
|---|---|---|
| Accuracy | 84.4% | 100%* |
| Inference | 0.76 ms/img | 2.31 ms/img |
| Training | Not required | ~121 s (CPU) |
| Parameters | ~4 rules | 530,482 |

\* on the 20% test split (160 images)

## Repo structure

```
├── article_en.md                    # Full analysis (English)
├── articulo.md                      # Full analysis (Spanish)
├── src/
│   ├── generar_dataset.py           # Generates 800 synthetic OK/NG images
│   ├── pipeline_clasico.py          # Defect detection with OpenCV (Otsu + contours)
│   ├── pipeline_deep_learning.py    # CNN in PyTorch, training + evaluation
│   ├── generar_imagenes_articulo.py    # Charts/mosaics (Spanish labels)
│   └── generar_imagenes_articulo_en.py # Charts/mosaics (English labels)
├── images/                          # Charts and examples (Spanish)
├── images_en/                       # Charts and examples (English)
├── resultados_clasico.json          # Classic pipeline metrics
└── resultados_dl.json               # CNN metrics (includes loss curve)
```

## How to run it

```bash
pip install opencv-python torch matplotlib numpy

python src/generar_dataset.py
python src/pipeline_clasico.py
python src/pipeline_deep_learning.py
python src/generar_imagenes_articulo_en.py   # or _articulo.py for Spanish
```

## Stack

Python · OpenCV · PyTorch · NumPy · Matplotlib

---

Personal portfolio project on computer vision applied to industrial quality inspection.
