"""
Generates the article images with English labels, reusing the same
synthetic dataset and pipeline results (no re-generation of data).
"""

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import glob
import sys
import json
sys.path.insert(0, "/home/claude/proyecto/src")
from pipeline_clasico import clasificar_pieza

OUT = "/home/claude/proyecto/images_en"


def sample_mosaic():
    ok_files = sorted(glob.glob("/home/claude/proyecto/data/ok/*.png"))[:4]
    ng_files = sorted(glob.glob("/home/claude/proyecto/data/ng/*.png"))[:4]

    fig, axes = plt.subplots(2, 4, figsize=(11, 6))
    for i, f in enumerate(ok_files):
        img = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB)
        axes[0, i].imshow(img)
        axes[0, i].axis("off")
        axes[0, i].set_title("OK", fontsize=11, color="#1a7a1a")
    for i, f in enumerate(ng_files):
        img = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB)
        axes[1, i].imshow(img)
        axes[1, i].axis("off")
        axes[1, i].set_title("NG (defect)", fontsize=11, color="#b32020")

    fig.suptitle("Samples from the synthetic parts dataset", fontsize=14)
    plt.tight_layout()
    plt.savefig(f"{OUT}/01_dataset_samples.png", dpi=150)
    plt.close()


def classic_detection_mosaic():
    ok_files = sorted(glob.glob("/home/claude/proyecto/data/ok/*.png"))[:3]
    ng_files = sorted(glob.glob("/home/claude/proyecto/data/ng/*.png"))[:3]
    files = ok_files + ng_files

    fig, axes = plt.subplots(1, 6, figsize=(16, 3.2))
    for i, f in enumerate(files):
        img = cv2.imread(f)
        label, circularity, debug_img = clasificar_pieza(img, devolver_debug=True)
        debug_img_rgb = cv2.cvtColor(debug_img, cv2.COLOR_BGR2RGB)
        axes[i].imshow(debug_img_rgb)
        axes[i].axis("off")
        color = "#1a7a1a" if label == "OK" else "#b32020"
        axes[i].set_title(f"{label}\ncirc={circularity:.2f}",
                           fontsize=10, color=color)

    fig.suptitle("Classic OpenCV pipeline: detected contour + circularity", fontsize=13)
    plt.tight_layout()
    plt.savefig(f"{OUT}/02_classic_detection.png", dpi=150)
    plt.close()


def comparison_chart(acc_classic, time_classic_ms, acc_dl, time_dl_ms):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    methods = ["OpenCV\n(classic)", "CNN\n(deep learning)"]
    colors = ["#3b7dd8", "#d87d3b"]

    accs = [acc_classic * 100, acc_dl * 100]
    bars = axes[0].bar(methods, accs, color=colors)
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_title("Test set accuracy")
    for b, v in zip(bars, accs):
        axes[0].text(b.get_x() + b.get_width()/2, v + 2, f"{v:.1f}%",
                     ha="center", fontsize=11, fontweight="bold")

    times = [time_classic_ms, time_dl_ms]
    bars2 = axes[1].bar(methods, times, color=colors)
    axes[1].set_ylabel("ms / image")
    axes[1].set_title("Inference time (CPU)")
    for b, v in zip(bars2, times):
        axes[1].text(b.get_x() + b.get_width()/2, v + 0.05, f"{v:.2f} ms",
                     ha="center", fontsize=11, fontweight="bold")

    fig.suptitle("Comparison: classic vision vs. deep learning", fontsize=14)
    plt.tight_layout()
    plt.savefig(f"{OUT}/03_comparison.png", dpi=150)
    plt.close()


def training_curve(losses):
    plt.figure(figsize=(8, 4.5))
    plt.plot(range(1, len(losses) + 1), losses, marker="o", markersize=3,
              color="#d87d3b")
    plt.xlabel("Epoch")
    plt.ylabel("Loss (cross-entropy)")
    plt.title("CNN training curve")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{OUT}/04_training_curve.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    sample_mosaic()
    classic_detection_mosaic()

    with open("/home/claude/proyecto/data/resultados_clasico.json") as f:
        r_classic = json.load(f)
    with open("/home/claude/proyecto/data/resultados_dl.json") as f:
        r_dl = json.load(f)

    comparison_chart(
        r_classic["accuracy"], r_classic["tiempo_inferencia_ms"],
        r_dl["accuracy"], r_dl["tiempo_inferencia_ms"],
    )
    training_curve(r_dl["losses"])

    print("All English images generated successfully.")
