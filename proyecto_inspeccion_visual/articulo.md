# Visión artificial en inspección de calidad: OpenCV clásico vs. Deep Learning

### Cuándo una red neuronal aporta valor real y cuándo un algoritmo clásico es la mejor opción

---

## Introducción

En robótica y automatización industrial es habitual encontrarse con el mismo problema: una cámara mira una pieza que pasa por una cinta transportadora y hay que decidir, en milisegundos, si esa pieza es válida o si tiene un defecto. Es el corazón de cualquier sistema de **inspección visual de calidad**.

Hoy, la respuesta por defecto de mucha gente es "usa una red neuronal". Y en muchos casos tiene sentido. Pero no siempre es la opción más rápida, más barata ni más fácil de mantener. En este artículo comparo, con un experimento reproducible, dos formas de resolver este mismo problema:

- Un **pipeline clásico de visión artificial** con OpenCV (sin aprendizaje, solo geometría y procesamiento de imagen).
- Una **CNN (red neuronal convolucional) pequeña**, entrenada desde cero con PyTorch.

Mismo dataset, mismo problema, dos filosofías distintas. El objetivo no es "ganar" con una técnica, sino entender **en qué condiciones conviene cada una**, con números reales encima de la mesa.

## El problema: detectar arandelas defectuosas

Para poder comparar de forma controlada, generé un dataset sintético de 800 imágenes (128×128 px) que simulan arandelas metálicas sobre una cinta transportadora:

- **400 piezas OK**: circulares, sin defectos.
- **400 piezas NG** (*not good*): con un defecto aleatorio de uno de estos tres tipos:
  - **Chip**: una muesca en el borde, como si faltara un trozo.
  - **Grieta**: una línea que atraviesa la pieza.
  - **Rebaba**: una protuberancia irregular en el borde exterior.

![Ejemplos del dataset](images/01_dataset_ejemplos.png)
*Muestras generadas sintéticamente. Los defectos son sutiles a propósito, para que el problema no sea trivial.*

Usar un dataset sintético (generado con el propio OpenCV) tiene una ventaja clave para este tipo de proyecto de portfolio: es **100% reproducible**, no depende de datasets externos con licencias dudosas, y permite controlar exactamente la dificultad del problema.

## Opción 1: Pipeline clásico con OpenCV

La idea del enfoque clásico es no "aprender" nada: en su lugar, se codifican explícitamente las reglas geométricas que definen una pieza válida.

**Pipeline implementado:**

1. Conversión a escala de grises + suavizado gaussiano.
2. Umbralización automática con el método de Otsu, para separar la pieza del fondo.
3. Limpieza morfológica (`close` + `open`) para eliminar ruido.
4. Extracción del contorno principal.
5. Cálculo de dos métricas geométricas:
   - **Circularidad**: `4π · área / perímetro²` — vale 1.0 para un círculo perfecto.
   - **Defectos de convexidad**: irregularidades en el borde respecto a su envolvente convexa (`convexityDefects` de OpenCV).
6. Regla de decisión: si la circularidad es mayor que 0.90 **y** no hay defectos de convexidad significativos → OK. Si no → NG.

```python
def clasificar_pieza(img_bgr):
    gris = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gris = cv2.GaussianBlur(gris, (5, 5), 0)
    _, binaria = cv2.threshold(gris, 0, 255,
                                cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    contornos, _ = cv2.findContours(binaria, cv2.RETR_EXTERNAL,
                                     cv2.CHAIN_APPROX_SIMPLE)
    c = max(contornos, key=cv2.contourArea)
    area = cv2.contourArea(c)
    perimetro = cv2.arcLength(c, True)
    circularidad = 4 * np.pi * area / (perimetro ** 2)

    hull = cv2.convexHull(c, returnPoints=False)
    defects = cv2.convexityDefects(c, hull)
    # ... contar defectos significativos y decidir OK/NG
```

El resultado visual del pipeline, con el contorno y la circularidad calculada sobre cada pieza:

![Detección clásica](images/02_deteccion_clasica.png)
*En verde, piezas clasificadas como OK; en rojo, NG. El valor de circularidad se muestra sobre cada imagen.*

Ningún dato de entrenamiento, ningún GPU, ninguna caja negra: cada decisión es explicable con una fórmula geométrica.

## Opción 2: CNN entrenada desde cero

Para la comparación, entrené una **CNN ligera** (pensada para poder ejecutarse en un dispositivo de borde tipo Jetson Nano o Raspberry Pi con acelerador), con esta arquitectura:

```python
class CNNPequena(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.clasificador = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 16 * 16, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 2),
        )
```

- 3 bloques convolucionales + 2 capas densas.
- **530.482 parámetros** entrenables.
- Entrenada 30 épocas con Adam (lr = 3·10⁻⁴), sobre el 80% del dataset (640 imágenes), evaluada sobre el 20% restante (160 imágenes).

Un detalle honesto que vale la pena compartir: en mi primer intento, con `learning rate = 1e-3` y sin `BatchNorm`, el modelo **no aprendía nada** (se quedaba estancado en el equivalente a "adivinar al azar"). Ajustando el learning rate y añadiendo normalización por lotes, el entrenamiento convergió con normalidad:

![Curva de entrenamiento](images/04_curva_entrenamiento.png)
*Evolución de la función de pérdida durante las 30 épocas de entrenamiento.*

Este tipo de ajuste fino de hiperparámetros es, en la práctica, buena parte del trabajo real al entrenar redes neuronales — y por eso lo dejo documentado en vez de ocultarlo.

## Comparativa de resultados

Con ambos sistemas evaluados sobre el mismo conjunto de test, estos son los números:

| Métrica | OpenCV clásico | CNN (deep learning) |
|---|---|---|
| **Accuracy** | 84.4% (675/800) | 100% (160/160)* |
| **Tiempo de inferencia** | 0.76 ms/imagen | 2.31 ms/imagen |
| **Tiempo de entrenamiento** | 0 s (no requiere) | ~121 s (30 épocas, CPU) |
| **Parámetros a mantener** | ~4 (umbrales y reglas) | 530.482 |
| **Interpretabilidad** | Alta (fórmulas explícitas) | Baja (caja negra) |
| **Requiere dataset etiquetado** | No | Sí (640 imágenes) |

*\*Evaluado sobre 160 imágenes de test (20% del dataset), no sobre las 800 totales.*

![Comparativa](images/03_comparativa.png)

### Lectura de los resultados

- **La CNN gana en precisión**, y lo hace con margen: los defectos tipo "grieta" son especialmente difíciles para el enfoque geométrico clásico, porque apenas afectan a la circularidad del contorno exterior. La red, en cambio, aprende a fijarse en la textura interior de la pieza.
- **El pipeline clásico gana en todo lo demás que importa en producción**: es 3 veces más rápido en inferencia, no necesita ni una sola imagen etiquetada, no necesita reentrenamiento si cambia la iluminación de forma controlada, y cada decisión se puede explicar con una fórmula a un auditor de calidad.
- El **coste de entrenamiento** de la CNN (2 minutos en CPU para este caso de juguete) crece rápidamente con datasets más grandes y modelos más profundos — en un caso real, hablaríamos de horas y de GPU.

## Conclusión: no es "cuál es mejor", es "cuál es mejor aquí"

Con este experimento controlado se puede argumentar algo que en la práctica industrial se ve constantemente: **la elección correcta depende del contexto**, no de qué técnica sea más nueva.

- Si el defecto es **geométricamente claro** (falta un trozo, la forma es irregular) y la iluminación está controlada, un pipeline clásico como el descrito puede ser suficiente, más barato de mantener, más rápido y más fácil de explicar a un cliente o a un auditor.
- Si los defectos son **sutiles, variables o dependen de textura/color** más que de forma —como la grieta de este experimento—, una red neuronal puede marcar la diferencia entre un sistema que funciona y uno que no.
- En muchos sistemas reales, la solución ganadora ni siquiera es "una u otra": es un **pipeline clásico como filtro rápido de primera pasada**, y una red neuronal reservada para los casos dudosos que el primero no resuelve con confianza.

Al final, la pregunta no es qué tecnología suena mejor en un currículum, sino qué problema hay que resolver, con qué datos se cuenta y qué restricciones de tiempo, coste e interpretabilidad tiene el sistema.

---

## Código y reproducibilidad

Todo el código de este experimento (generación del dataset, pipeline clásico, entrenamiento de la CNN y generación de gráficos) está disponible y es 100% reproducible con:

```bash
pip install opencv-python torch matplotlib numpy

python src/generar_dataset.py            # genera el dataset sintético
python src/pipeline_clasico.py           # evalúa el pipeline OpenCV
python src/pipeline_deep_learning.py     # entrena y evalúa la CNN
python src/generar_imagenes_articulo.py  # genera las imágenes/gráficos
```

**Stack usado:** Python · OpenCV · PyTorch · NumPy · Matplotlib

---

*Este proyecto forma parte de una serie de análisis técnicos sobre robótica, visión artificial e IA aplicada. Si tienes comentarios o quieres discutir el enfoque, ¡abro el debate en los comentarios!*
