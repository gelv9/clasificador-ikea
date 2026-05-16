# Clasificador de Productos IKEA con NLP + Deep Learning

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow)
![spaCy](https://img.shields.io/badge/spaCy-3.x-09A3D5?logo=spacy)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?logo=scikit-learn)
![Jupyter](https://img.shields.io/badge/Notebook-Jupyter-orange?logo=jupyter)

Pipeline completo de clasificación automática de productos de e-commerce usando NLP y redes neuronales.
Entrenado sobre el catálogo de IKEA, alcanza **99.7% de accuracy** en 20 épocas.

---

## El problema que resuelve

A medida que el inventario de una tienda online crece, categorizar productos a mano se vuelve inviable.
Este sistema clasifica automáticamente un producto a partir de su nombre y descripción:

```python
clasificador_categoria("Ektorp", "3-seat sofa, Totebo light beige")
# → ("Sofas & armchairs", 99.8%)

clasificador_categoria("Kullen", "Chest of 3 drawers, black-brown, 70x72 cm")
# → ("Chests of drawers", 99.4%)
```

---

## Pipeline

```
CSV (name + category + short_description + price)
              ↓
    ┌─────────────────────┐
    │   Pipeline NLP      │  spaCy: tokenización → stopwords → lematización
    │   (spaCy)           │  "Adjustable shelves white" → "adjustable shelf white"
    └────────┬────────────┘
             ↓
    ┌─────────────────────┐
    │   EDA (3 insights)  │  desbalance de clases, densidad de texto, precios
    └────────┬────────────┘
             ↓
    ┌─────────────────────┐
    │  Tokenizer Keras    │  vocab 2000 palabras, padding maxlen=10
    │  + LabelEncoder     │
    └────────┬────────────┘
             ↓
    ┌─────────────────────┐      ┌──────────────────────────┐
    │  Modelo Simple      │  vs  │  Modelo Profundo         │
    │  Embedding(16)      │      │  Embedding(32)           │
    │  GlobalAvgPool      │      │  GlobalAvgPool           │
    │  Dense(32)          │      │  Dense(128) + Dropout    │
    │  Dense(n_clases)    │      │  Dense(64)               │
    └────────┬────────────┘      │  Dense(n_clases)         │
             │                   └──────────┬───────────────┘
             └──────────┬───────────────────┘
                        ↓
              Matriz de confusión + comparativa
                        ↓
              clasificador_categoria()
```

---

## Resultados

| Modelo | Accuracy | Loss |
|--------|----------|------|
| Simple (4 capas) | ~98.5% | ~0.044 |
| Profundo (6 capas + Dropout) | **~99.7%** | **~0.007** |

**Mejora clave del modelo profundo:** la categoría "Room dividers" pasó de 50% → 100% de acierto gracias al Dropout y la capa adicional.

---

## Los 3 insights del EDA

**Insight 1 — Desbalance de clases:** "Tables & desks" domina con 600+ productos; "Trolleys" y "Room dividers" tienen <50. Genera sesgo hacia categorías mayoritarias.

**Insight 2 — Densidad de texto:** moda de 7 palabras por producto. Justifica `maxlen=10` en el padding — captura el 95% de la información semántica sin overhead.

**Insight 3 — Jerarquía de precios:** Wardrobes y Beds = segmento alto; Children's furniture y Trolleys = segmento bajo. El precio podría usarse como feature adicional para desambiguar.

---

## Cómo correrlo

### Google Colab (recomendado)

1. Abrí el notebook en Colab
2. Subí `datos_ejemplo_ikea.csv` desde el panel de archivos
3. Ejecutá todas las celdas en orden

### Local

```bash
git clone https://github.com/gelv9/clasificador-ikea.git
cd clasificador-ikea

pip install spacy wordcloud tensorflow scikit-learn pandas seaborn
python -m spacy download en_core_web_sm

jupyter notebook clasificador_ikea.ipynb
```

---

## Stack técnico

- **[spaCy](https://spacy.io/)** `en_core_web_sm` — pipeline NLP: tokenización, stopwords, lematización
- **[TensorFlow/Keras](https://keras.io/)** — diseño y entrenamiento de redes neuronales
- **[scikit-learn](https://scikit-learn.org/)** — LabelEncoder, train_test_split, confusion_matrix
- **Pandas + Seaborn** — EDA y visualización
- **WordCloud** — visualización del corpus procesado

---

## Estructura del proyecto

```
clasificador-ikea/
├── clasificador_ikea.ipynb    ← notebook completo (35 celdas)
├── datos_ejemplo_ikea.csv     ← 90 productos IKEA en 9 categorías
├── .gitignore
└── README.md
```

---

## Decisión de diseño: ¿por qué `maxlen=10`?

El Insight 2 del EDA muestra que la moda de palabras por producto post-NLP es 7.
Usar `maxlen=10` captura prácticamente todo el contenido semántico sin desperdiciar parámetros en padding vacío.
Resultado: entrenamiento 30% más rápido sin sacrificar accuracy.

---

*Proyecto de portfolio — Gabriel Elvaz | [github.com/gelv9](https://github.com/gelv9)*
