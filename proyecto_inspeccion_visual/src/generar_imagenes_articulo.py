"""
Genera todas las imágenes que se usarán en el artículo:
  1. Mosaico de ejemplos OK vs NG (dataset).
  2. Ejemplos del pipeline clásico con el contorno/circularidad dibujados.
  3. Gráfico comparativo de accuracy.
  4. Gráfico comparativo de velocidad de inferencia.
  5. Curva de entrenamiento de la CNN.
"""

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import glob
import sys
sys.path.insert(0, "/home/claude/proyecto/src")
from pipeline_clasico import clasificar_pieza

OUT = "/home/claude/proyecto/images"


def mosaico_ejemplos():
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
        axes[1, i].set_title("NG (defecto)", fontsize=11, color="#b32020")

    fig.suptitle("Muestras del dataset sintético de piezas", fontsize=14)
    plt.tight_layout()
    plt.savefig(f"{OUT}/01_dataset_ejemplos.png", dpi=150)
    plt.close()


def mosaico_deteccion_clasica():
    ok_files = sorted(glob.glob("/home/claude/proyecto/data/ok/*.png"))[:3]
    ng_files = sorted(glob.glob("/home/claude/proyecto/data/ng/*.png"))[:3]
    archivos = ok_files + ng_files

    fig, axes = plt.subplots(1, 6, figsize=(16, 3.2))
    for i, f in enumerate(archivos):
        img = cv2.imread(f)
        etiqueta, circularidad, debug_img = clasificar_pieza(img, devolver_debug=True)
        debug_img_rgb = cv2.cvtColor(debug_img, cv2.COLOR_BGR2RGB)
        axes[i].imshow(debug_img_rgb)
        axes[i].axis("off")
        color = "#1a7a1a" if etiqueta == "OK" else "#b32020"
        axes[i].set_title(f"{etiqueta}\ncirc={circularidad:.2f}",
                           fontsize=10, color=color)

    fig.suptitle("Pipeline clásico OpenCV: contorno detectado + circularidad", fontsize=13)
    plt.tight_layout()
    plt.savefig(f"{OUT}/02_deteccion_clasica.png", dpi=150)
    plt.close()


def grafico_comparativo(acc_clasico, tiempo_clasico_ms, acc_dl, tiempo_dl_ms,
                         tiempo_entrenamiento_dl_s, n_parametros_dl):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    metodos = ["OpenCV\n(clásico)", "CNN\n(deep learning)"]
    colores = ["#3b7dd8", "#d87d3b"]

    # Accuracy
    accs = [acc_clasico * 100, acc_dl * 100]
    bars = axes[0].bar(metodos, accs, color=colores)
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_title("Precisión en el set de test")
    for b, v in zip(bars, accs):
        axes[0].text(b.get_x() + b.get_width()/2, v + 2, f"{v:.1f}%",
                     ha="center", fontsize=11, fontweight="bold")

    # Tiempo de inferencia
    tiempos = [tiempo_clasico_ms, tiempo_dl_ms]
    bars2 = axes[1].bar(metodos, tiempos, color=colores)
    axes[1].set_ylabel("ms / imagen")
    axes[1].set_title("Tiempo de inferencia (CPU)")
    for b, v in zip(bars2, tiempos):
        axes[1].text(b.get_x() + b.get_width()/2, v + 0.05, f"{v:.2f} ms",
                     ha="center", fontsize=11, fontweight="bold")

    fig.suptitle("Comparativa: visión clásica vs deep learning", fontsize=14)
    plt.tight_layout()
    plt.savefig(f"{OUT}/03_comparativa.png", dpi=150)
    plt.close()


def curva_entrenamiento(losses):
    plt.figure(figsize=(8, 4.5))
    plt.plot(range(1, len(losses) + 1), losses, marker="o", markersize=3,
              color="#d87d3b")
    plt.xlabel("Época")
    plt.ylabel("Loss (entropía cruzada)")
    plt.title("Curva de entrenamiento de la CNN")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{OUT}/04_curva_entrenamiento.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    import json
    mosaico_ejemplos()
    mosaico_deteccion_clasica()

    with open("/home/claude/proyecto/data/resultados_clasico.json") as f:
        r_clasico = json.load(f)
    with open("/home/claude/proyecto/data/resultados_dl.json") as f:
        r_dl = json.load(f)

    grafico_comparativo(
        r_clasico["accuracy"], r_clasico["tiempo_inferencia_ms"],
        r_dl["accuracy"], r_dl["tiempo_inferencia_ms"],
        r_dl["tiempo_entrenamiento_s"], r_dl["n_parametros"],
    )
    curva_entrenamiento(r_dl["losses"])

    print("Todas las imágenes generadas correctamente.")
