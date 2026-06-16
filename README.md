# Clasificación de Dígitos MNIST: MLP vs CNN

Implementación, entrenamiento y análisis comparativo de redes neuronales para el
reconocimiento de dígitos manuscritos (MNIST) usando **PyTorch**. Proyecto de la tarea del
curso *Redes Neuronales y Aprendizaje Profundo*.

El objetivo no es solo alcanzar buena precisión, sino **comprender las diferencias entre
arquitecturas** (MLP vs CNN), **analizar el sobreajuste y la generalización**, y **evaluar el
impacto de técnicas de regularización**.

> **Autor:** Niels Pacheco-Barrios

[![CI](https://github.com/nielspac177/mnist-mlp-vs-cnn/actions/workflows/ci.yml/badge.svg)](https://github.com/nielspac177/mnist-mlp-vs-cnn/actions/workflows/ci.yml)

---

## Resultados principales

| Modelo | Parámetros | Val Acc | Test Acc | Observaciones |
|--------|-----------:|:-------:|:--------:|---------------|
| MLP | 535,818 | 98.05% | 98.19% | Modelo base; sobreajuste visible (gap train–val) |
| CNN | 421,834 | 99.05% | 99.17% | Mejor con **menos** parámetros que el MLP |
| CNN + Regularización | 421,834 | 99.47% | **99.50%** | Mejor generalización; supera la meta del 98% |

> Resultados reales obtenidos con PyTorch 2.12 sobre Apple Silicon (MPS), semilla 42.
> Solo 50 de las 10,000 imágenes de prueba se clasifican mal con la CNN regularizada.

### Ablación individual de regularización

Partiendo de la CNN base, se activa **una técnica a la vez** (mismo presupuesto de épocas) para aislar
su contribución:

| Configuración | Test Acc | Errores (de 10 000) |
|---------------|:--------:|:-------------------:|
| CNN base (ninguna) | 99.17% | 83 |
| + Dropout | 99.19% | 81 |
| + Weight decay | 99.01% | 99 |
| + Augmentation | **99.30%** | 70 |
| + LR scheduling | 99.26% | 74 |
| CNN + Reg. (las cuatro) | **99.50%** | 50 |

Hallazgos: el **data augmentation** es la técnica individual más efectiva; el **weight decay por sí
solo empeora** levemente (subajuste a este presupuesto); y **combinar las cuatro es sinérgico**, no
aditivo: juntas (99.50%) baten a cualquiera por separado. Reproducible con
`uv run python scripts/run_all.py --reg-ablation-only`.

Los números exactos y su análisis están en [`report/report.pdf`](report/report.pdf) y en
[`results/metrics.json`](results/metrics.json) (fuente de verdad, regenerada en cada entrenamiento).
Los valores numéricos del reporte LaTeX **no están escritos a mano**: se generan automáticamente
desde `metrics.json` (módulo `mnist_dl.report_macros` → `results/tables/report_macros.tex`), por lo
que el reporte no puede divergir de los datos al re-entrenar.

---

## Reproducibilidad rápida

Requisitos: [`uv`](https://docs.astral.sh/uv/) (gestor de entornos/paquetes) y, para el reporte,
una instalación de LaTeX con `pdflatex` (p. ej. MacTeX o TeX Live).

```bash
# 1. Clonar
git clone https://github.com/nielspac177/mnist-mlp-vs-cnn.git
cd mnist-mlp-vs-cnn

# 2. Crear entorno e instalar dependencias (Python 3.12 + PyTorch)
make setup            # equivale a: uv sync --extra dev

# 3. Ejecutar las pruebas
make test             # pytest (12 pruebas)

# 4. Entrenar los 3 modelos + ablación y regenerar resultados/figuras
make train            # equivale a: uv run python scripts/run_all.py

# 5. Compilar el reporte PDF
make report           # pdflatex + bibtex -> report/report.pdf

# Todo de una vez:
make all              # setup + test + train + report
```

El dispositivo se autodetecta (**MPS** en Apple Silicon, **CUDA** si está disponible, si no **CPU**).
La semilla global es `42`; la partición train/val es determinista. En MPS algunas operaciones no son
totalmente deterministas, por lo que puede haber variaciones mínimas entre ejecuciones.

### Comandos individuales

```bash
# Entrenar un solo modelo a partir de su configuración
uv run python scripts/train.py --config configs/cnn.yaml

# Evaluar un checkpoint en el test set
uv run python scripts/evaluate.py --checkpoint checkpoints/cnn.pt

# Prueba de humo (2 épocas) para verificar el pipeline
uv run python scripts/run_all.py --quick

# Solo la ablación individual de regularización (no re-entrena los 3 modelos;
# se fusiona en el metrics.json existente)
uv run python scripts/run_all.py --reg-ablation-only
```

---

## Estructura del proyecto

```
mnist-mlp-vs-cnn/
├── configs/                 # Hiperparámetros versionados (YAML)
│   ├── mlp.yaml             #   Parte A: modelo base MLP
│   ├── cnn.yaml             #   Parte B: CNN
│   └── cnn_reg.yaml         #   Parte C: CNN + regularización (4 técnicas)
├── src/mnist_dl/            # Paquete instalable
│   ├── data.py              #   MNIST -> train/val/test (sin fuga), normalización, augmentation
│   ├── models/mlp.py        #   MLP: 784 -> 512 -> 256 -> 10
│   ├── models/cnn.py        #   CNN: 2×(Conv-BN-ReLU-Pool) -> FC -> 10
│   ├── engine.py            #   Bucles train/eval, early stopping, historial
│   ├── metrics.py           #   Exactitud, matriz de confusión, conteo de parámetros
│   ├── viz.py               #   Curvas, matrices de confusión, ejemplos de predicciones
│   ├── experiment.py        #   Orquestación de un experimento de principio a fin
│   ├── config.py            #   Carga de configuración YAML
│   └── utils.py             #   Semilla, dispositivo, tiempos, E/S
├── scripts/
│   ├── train.py             #   CLI: entrena un modelo
│   ├── evaluate.py          #   CLI: evalúa un checkpoint
│   └── run_all.py           #   CLI: reproduce TODOS los experimentos + ablación
├── tests/                   # pytest: formas, conteo de parámetros, sin fuga, overfit de 1 lote
├── results/                 # Generado: metrics.json, history/*.csv, figures/*.png, tables/*.tex
├── report/                  # report.tex, refs.bib -> report.pdf
├── Makefile  pyproject.toml  uv.lock  .python-version
└── .github/workflows/ci.yml # Lint + tests + smoke test (CPU)
```

---

## Arquitecturas

**MLP (Parte A).** Entrada aplanada de 784, dos capas ocultas (512 y 256) con ReLU, salida de
10 logits. Sirve como línea base y para ilustrar el sobreajuste.

**CNN (Parte B).** Dos bloques convolucionales `Conv(3×3)–BatchNorm–ReLU–MaxPool(2)` con 32 y 64
canales, seguidos de una capa totalmente conectada de 128 unidades y la capa de salida de 10 logits.

**CNN + Regularización (Parte C).** La misma CNN combinada con **cuatro** técnicas (el enunciado
pide al menos dos):

1. **Dropout** (`p = 0.25`) antes de la capa de salida.
2. **Weight decay** (L2, `λ = 5×10⁻⁴`) en el optimizador.
3. **Data augmentation** (`RandomAffine`: rotación ±10° y traslación ±10%).
4. **Learning rate scheduling** (`CosineAnnealingLR`).

Todos los modelos se entrenan con Adam y `CrossEntropyLoss`, con **early stopping** sobre la
exactitud de validación (se conservan los pesos de la mejor época).

---

## Datos

`torchvision.datasets.MNIST` (se descarga automáticamente en `data/`). El conjunto oficial de
entrenamiento (60,000) se divide de forma reproducible en **54,000 train / 6,000 validación**; el
conjunto de **prueba (10,000)** se reserva exclusivamente para la evaluación final. Normalización
estándar con media `0.1307` y desviación `0.3081`. El *data augmentation* se aplica **solo** al
subconjunto de entrenamiento de la variante regularizada.

---

## Licencia

[MIT](LICENSE) © Niels Pacheco-Barrios.
