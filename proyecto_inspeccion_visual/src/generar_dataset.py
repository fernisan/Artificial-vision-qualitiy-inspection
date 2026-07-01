"""
Genera un dataset sintético de "arandelas" metálicas para simular
una línea de inspección visual de calidad.

Cada imagen contiene una pieza circular sobre un fondo tipo cinta
transportadora. Las piezas pueden ser:
  - OK: circulares, sin defectos.
  - NG (defectuosa): con muesca/chip, rebaba, o grieta.

Esto imita un caso real de control de calidad industrial donde
se necesita clasificar piezas rápidamente.
"""

import cv2
import numpy as np
import random
import os

random.seed(42)
np.random.seed(42)

IMG_SIZE = 128
N_PER_CLASS = 400  # 400 OK + 400 NG = 800 imágenes


def fondo_cinta(size):
    """Genera un fondo con textura tipo metal/cinta transportadora."""
    base = np.full((size, size), 60, dtype=np.uint8)
    ruido = np.random.normal(0, 6, (size, size)).astype(np.int16)
    base = np.clip(base.astype(np.int16) + ruido, 0, 255).astype(np.uint8)
    # líneas sutiles horizontales (textura de la cinta)
    for y in range(0, size, 4):
        base[y, :] = np.clip(base[y, :].astype(int) + random.randint(-4, 4), 0, 255)
    return cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)


def pieza_ok(size):
    img = fondo_cinta(size)
    centro = (size // 2 + random.randint(-4, 4), size // 2 + random.randint(-4, 4))
    radio_ext = random.randint(38, 44)
    radio_int = radio_ext - random.randint(12, 16)
    color = (180, 180, 185)
    cv2.circle(img, centro, radio_ext, color, -1, lineType=cv2.LINE_AA)
    cv2.circle(img, centro, radio_int, (60, 60, 62), -1, lineType=cv2.LINE_AA)
    # pequeño brillo especular
    cv2.ellipse(img, centro, (radio_ext - 6, radio_ext - 6), 0, 200, 260,
                (220, 220, 225), 2)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    return img, centro, radio_ext, radio_int


def pieza_defectuosa(size):
    img, centro, radio_ext, radio_int = pieza_ok(size)
    tipo = random.choice(["chip", "grieta", "rebaba"])

    if tipo == "chip":
        # muesca: borra un sector del anillo con el color de fondo
        angulo = random.uniform(0, 360)
        ang_amplitud = random.uniform(18, 40)
        mask = np.zeros((size, size), dtype=np.uint8)
        cv2.ellipse(mask, centro, (radio_ext + 2, radio_ext + 2), 0,
                    angulo, angulo + ang_amplitud, 255, -1)
        fondo = fondo_cinta(size)
        img[mask > 0] = fondo[mask > 0]

    elif tipo == "grieta":
        # línea oscura irregular que atraviesa la pieza
        pt1 = (centro[0] + random.randint(-radio_ext, radio_ext),
               centro[1] + random.randint(-radio_ext, radio_ext))
        pt2 = (centro[0] + random.randint(-radio_ext, radio_ext),
               centro[1] + random.randint(-radio_ext, radio_ext))
        cv2.line(img, pt1, pt2, (20, 20, 20), 2, lineType=cv2.LINE_AA)

    elif tipo == "rebaba":
        # protuberancia irregular en el borde exterior
        angulo = random.uniform(0, 360)
        rad = angulo * np.pi / 180
        px = int(centro[0] + (radio_ext + random.randint(4, 10)) * np.cos(rad))
        py = int(centro[1] + (radio_ext + random.randint(4, 10)) * np.sin(rad))
        cv2.circle(img, (px, py), random.randint(4, 7), (170, 170, 175), -1,
                   lineType=cv2.LINE_AA)

    img = cv2.GaussianBlur(img, (3, 3), 0)
    return img


def generar():
    base_dir = "/home/claude/proyecto/data"
    for split in ["ok", "ng"]:
        os.makedirs(os.path.join(base_dir, split), exist_ok=True)

    for i in range(N_PER_CLASS):
        img = pieza_ok(IMG_SIZE)[0]
        cv2.imwrite(os.path.join(base_dir, "ok", f"ok_{i:04d}.png"), img)

    for i in range(N_PER_CLASS):
        img = pieza_defectuosa(IMG_SIZE)
        cv2.imwrite(os.path.join(base_dir, "ng", f"ng_{i:04d}.png"), img)

    print(f"Generadas {N_PER_CLASS} imágenes OK y {N_PER_CLASS} imágenes NG")


if __name__ == "__main__":
    generar()
