"""
Pipeline de visión artificial CLÁSICA (sin deep learning) para
clasificar piezas como OK / NG.

Estrategia:
  1. Convertir a escala de grises y suavizar.
  2. Umbralizar (threshold) para separar la pieza del fondo.
  3. Encontrar el contorno principal (la pieza).
  4. Calcular métricas geométricas: circularidad, área, nº de
     defectos en el contorno (convexity defects).
  5. Si la pieza no es suficientemente circular o tiene defectos
     de convexidad significativos -> NG.

Esto es exactamente el tipo de solución "clásica" que se usaba
(y se sigue usando) en muchas líneas de inspección industrial
antes de introducir deep learning: rápida, interpretable y sin
necesidad de entrenamiento ni GPU.
"""

import cv2
import numpy as np
import os
import glob
import time


def clasificar_pieza(img_bgr, devolver_debug=False):
    gris = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gris = cv2.GaussianBlur(gris, (5, 5), 0)

    # Umbral automático (Otsu) para separar pieza / fondo
    _, binaria = cv2.threshold(gris, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Limpieza morfológica
    kernel = np.ones((3, 3), np.uint8)
    binaria = cv2.morphologyEx(binaria, cv2.MORPH_CLOSE, kernel, iterations=2)
    binaria = cv2.morphologyEx(binaria, cv2.MORPH_OPEN, kernel, iterations=1)

    contornos, _ = cv2.findContours(binaria, cv2.RETR_EXTERNAL,
                                     cv2.CHAIN_APPROX_SIMPLE)

    debug_img = img_bgr.copy()

    if not contornos:
        return ("NG", 0.0, debug_img) if devolver_debug else "NG"

    c = max(contornos, key=cv2.contourArea)
    area = cv2.contourArea(c)
    perimetro = cv2.arcLength(c, True)

    if perimetro == 0 or area < 300:
        return ("NG", 0.0, debug_img) if devolver_debug else "NG"

    # Circularidad: 1.0 = círculo perfecto
    circularidad = 4 * np.pi * area / (perimetro ** 2)

    # Defectos de convexidad (irregularidades en el borde)
    hull = cv2.convexHull(c, returnPoints=False)
    n_defectos_significativos = 0
    try:
        defects = cv2.convexityDefects(c, hull)
        if defects is not None:
            for i in range(defects.shape[0]):
                _, _, _, dist = defects[i, 0]
                if dist / 256.0 > 3.5:  # profundidad del defecto en px
                    n_defectos_significativos += 1
    except cv2.error:
        pass

    es_ok = circularidad > 0.90 and n_defectos_significativos == 0

    if devolver_debug:
        color = (0, 200, 0) if es_ok else (0, 0, 255)
        cv2.drawContours(debug_img, [c], -1, color, 2)
        etiqueta = "OK" if es_ok else "NG"
        cv2.putText(debug_img, f"{etiqueta} (circ={circularidad:.2f})",
                    (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        return ("OK" if es_ok else "NG", circularidad, debug_img)

    return "OK" if es_ok else "NG"


def evaluar_dataset():
    ok_files = sorted(glob.glob("/home/claude/proyecto/data/ok/*.png"))
    ng_files = sorted(glob.glob("/home/claude/proyecto/data/ng/*.png"))

    correctos = 0
    total = 0
    t0 = time.time()

    for f in ok_files:
        img = cv2.imread(f)
        pred = clasificar_pieza(img)
        correctos += (pred == "OK")
        total += 1

    for f in ng_files:
        img = cv2.imread(f)
        pred = clasificar_pieza(img)
        correctos += (pred == "NG")
        total += 1

    t1 = time.time()
    accuracy = correctos / total
    tiempo_por_imagen_ms = (t1 - t0) / total * 1000

    print(f"[Clásico OpenCV] Accuracy: {accuracy:.4f} "
          f"({correctos}/{total}) | "
          f"Tiempo medio por imagen: {tiempo_por_imagen_ms:.3f} ms")

    import json
    with open("/home/claude/proyecto/data/resultados_clasico.json", "w") as f:
        json.dump({
            "accuracy": accuracy,
            "correctos": correctos,
            "total": total,
            "tiempo_inferencia_ms": tiempo_por_imagen_ms,
        }, f, indent=2)

    return accuracy, tiempo_por_imagen_ms


if __name__ == "__main__":
    evaluar_dataset()
