"""
Pipeline de DEEP LEARNING: una CNN pequeña entrenada desde cero
para clasificar piezas OK / NG, usando el mismo dataset sintético
que el pipeline clásico.

Objetivo: comparar de forma justa accuracy y velocidad de
inferencia frente al enfoque clásico de OpenCV.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import cv2
import numpy as np
import glob
import time
import random

random.seed(42)
torch.manual_seed(42)

IMG_SIZE = 128
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class PiezasDataset(Dataset):
    def __init__(self, ok_files, ng_files):
        self.files = [(f, 0) for f in ok_files] + [(f, 1) for f in ng_files]
        random.shuffle(self.files)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path, label = self.files[idx]
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        img = img.astype(np.float32) / 255.0
        img = torch.from_numpy(img).unsqueeze(0)  # (1, H, W)
        return img, label


class CNNPequena(nn.Module):
    """CNN ligera: 3 bloques conv + 2 capas densas.
    Pensada para poder correr en CPU/edge (Jetson, RPi con acelerador)."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(), nn.MaxPool2d(2),    # 64
            nn.Conv2d(8, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),  # 32
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2), # 16
        )
        self.clasificador = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 16 * 16, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        x = self.features(x)
        return self.clasificador(x)


def entrenar_y_evaluar():
    ok_files = sorted(glob.glob("/home/claude/proyecto/data/ok/*.png"))
    ng_files = sorted(glob.glob("/home/claude/proyecto/data/ng/*.png"))

    dataset = PiezasDataset(ok_files, ng_files)
    n_total = len(dataset)
    n_train = int(n_total * 0.8)
    n_test = n_total - n_train
    train_ds, test_ds = random_split(dataset, [n_train, n_test],
                                      generator=torch.Generator().manual_seed(42))

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    modelo = CNNPequena().to(DEVICE)
    n_parametros = sum(p.numel() for p in modelo.parameters())
    optimizador = optim.Adam(modelo.parameters(), lr=3e-4)
    criterio = nn.CrossEntropyLoss()

    EPOCHS = 30
    modelo.train()
    losses = []
    t_train_ini = time.time()
    for epoch in range(EPOCHS):
        total_loss = 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizador.zero_grad()
            salida = modelo(imgs)
            loss = criterio(salida, labels)
            loss.backward()
            optimizador.step()
            total_loss += loss.item()
        epoch_loss = total_loss / len(train_loader)
        losses.append(epoch_loss)
        print(f"Epoch {epoch+1}/{EPOCHS} - loss: {epoch_loss:.4f}")
    t_train_fin = time.time()

    # Evaluación
    modelo.eval()
    correctos = 0
    total = 0
    t0 = time.time()
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            salida = modelo(imgs)
            preds = salida.argmax(dim=1)
            correctos += (preds == labels).sum().item()
            total += labels.size(0)
    t1 = time.time()

    accuracy = correctos / total
    tiempo_por_imagen_ms = (t1 - t0) / total * 1000
    tiempo_entrenamiento_s = t_train_fin - t_train_ini

    print(f"\n[Deep Learning - CNN] Accuracy test: {accuracy:.4f} "
          f"({correctos}/{total})")
    print(f"Parámetros del modelo: {n_parametros:,}")
    print(f"Tiempo de entrenamiento: {tiempo_entrenamiento_s:.1f} s "
          f"({EPOCHS} épocas, dispositivo: {DEVICE})")
    print(f"Tiempo medio de inferencia por imagen: {tiempo_por_imagen_ms:.3f} ms")

    torch.save(modelo.state_dict(), "/home/claude/proyecto/data/modelo_cnn.pt")

    resultado = {
        "accuracy": accuracy,
        "n_parametros": n_parametros,
        "tiempo_entrenamiento_s": tiempo_entrenamiento_s,
        "tiempo_inferencia_ms": tiempo_por_imagen_ms,
        "n_test": total,
        "losses": losses,
    }

    import json
    with open("/home/claude/proyecto/data/resultados_dl.json", "w") as f:
        json.dump(resultado, f, indent=2)

    return resultado


if __name__ == "__main__":
    entrenar_y_evaluar()
