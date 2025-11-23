# Modelo Híbrido CNN-LSTM para Predicción de Consumo de Energía

## Concepto General

El modelo **CNN-LSTM** combina dos arquitecturas poderosas:

- **CNN (Convolutional Neural Networks)**: Experta en extraer **patrones locales y características** de los datos
- **LSTM (Long Short-Term Memory)**: Experta en capturar **dependencias temporales a largo plazo**

En este proyecto, se utiliza para predecir consumo de energía aprovechando lo mejor de ambos mundos.

---

## Cómo Funciona el Flujo de Datos

### 1️⃣ **Entrada: Serie Temporal**
```
30 días de datos de energía (sequence_length=30)
↓
Formato: (batch_size, 30 pasos temporales, características)
```

### 2️⃣ **Bloque CNN 1: Extrae Patrones Locales**
```
Conv1D(64 filtros) → Conv1D(64 filtros) → MaxPooling → Dropout
        ↓
Busca patrones pequeños en ventanas de tamaño 3
(ej: "cada 3 horas hay un pico de consumo")
Resultado: Reduce la secuencia de 30 → 15 pasos
```

### 3️⃣ **Bloque CNN 2: Extrae Patrones Abstractos**
```
Conv1D(128 filtros) → Conv1D(128 filtros) → MaxPooling → Dropout
        ↓
Combina los patrones anteriores en patrones más complejos
(ej: "patrones horarios se relacionan con patrones diarios")
Resultado: Reduce de 15 → 7 pasos (más comprimido)
```

### 4️⃣ **Bloque LSTM: Captura Dependencias Temporales**
```
LSTM(128 unidades, return_sequences=True)
    ↓
LSTM(64 unidades, return_sequences=False)
    ↓ Toma solo el último output (resumen del contexto temporal)
```
**Qué hace**: Analiza toda la secuencia y recuerda qué fue importante a lo largo del tiempo
- *Ejemplo*: "Si hace 5 días hubo pico de consumo, probablemente hoy también"

### 5️⃣ **Capas Densas: Predicción Final**
```
Dense(128) → ReLU → BatchNorm → Dropout
    ↓
Dense(64) → ReLU → BatchNorm → Dropout
    ↓
Dense(1 o más) → Predicción final
```

---

## Flujo Visual Completo

```
ENTRADA (30 días × características)
    ↓
[CNN] Extrae patrones locales (filtros 64)
    ↓ (secuencia: 30 → 15)
[CNN] Extrae patrones abstractos (filtros 128)
    ↓ (secuencia: 15 → 7)
[LSTM] Captura contexto temporal (128 unidades)
    ↓
[LSTM] Refina comprensión (64 unidades)
    ↓ (extrae solo el último paso)
[Dense] Procesa características
    ↓
[Dense] Genera predicción
    ↓
SALIDA: Predicción de consumo próximos días
```

---

## ¿Por Qué CNN + LSTM?

| Componente | Especialidad | Beneficio |
|------------|-------------|-----------|
| **CNN** | Detectar patrones locales | Identifica ciclos horarios, diarios, semanales |
| **LSTM** | Memoria de largo plazo | Recuerda eventos importantes pasados |
| **Combinación** | Ambos | CNN comprime información, LSTM la interpreta temporalmente |

---

## Arquitectura Detallada

### TensorFlow/Keras

```python
Sequential([
    # Bloque CNN 1
    Conv1D(64, kernel_size=3, activation='relu', padding='same'),
    BatchNormalization(),
    Conv1D(64, kernel_size=3, activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling1D(2),
    Dropout(0.3),

    # Bloque CNN 2
    Conv1D(128, kernel_size=3, activation='relu', padding='same'),
    BatchNormalization(),
    Conv1D(128, kernel_size=3, activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling1D(2),
    Dropout(0.3),

    # Bloque LSTM
    LSTM(128, return_sequences=True),
    Dropout(0.3),
    LSTM(64, return_sequences=False),
    Dropout(0.3),

    # Capas Densas
    Dense(128, activation='relu'),
    BatchNormalization(),
    Dropout(0.3),
    Dense(64, activation='relu'),
    BatchNormalization(),
    Dropout(0.2),

    # Salida
    Dense(forecast_horizon)
])
```

### PyTorch

La implementación en PyTorch (`cnn_lstm_pytorch.py`) proporciona la misma arquitectura con control explícito sobre cada componente:
- Clases separadas para Conv1D, BatchNorm1D, LSTM
- Forward pass transparente
- Mejor para debugging y experimentos

---

## Características Adicionales del Modelo

✅ **Batch Normalization**: Estabiliza el entrenamiento
✅ **Dropout**: Evita sobreajuste (30% a 20% según layer)
✅ **Early Stopping**: Detiene si no mejora (patience=20)
✅ **Learning Rate Reduction**: Ajusta aprendizaje dinámicamente (factor=0.5)

---

## Configuración de Entrenamiento

- **Loss Function**: Mean Squared Error (MSE)
- **Optimizer**: Adam (learning_rate=0.001)
- **Batch Size**: 32
- **Epochs**: 100 (con early stopping)
- **Ventana de entrada**: 30 días
- **Predicción**: Configurable (1 día o más)

---

## Preprocesamiento de Datos

El modelo crea secuencias a partir de series temporales:

```python
# Normalización de features y target
features_scaled = scaler_features.fit_transform(df[feature_cols])
target_scaled = scaler_target.fit_transform(df[[target_col]])

# Creación de ventanas
for i in range(len(df) - sequence_length - forecast_horizon + 1):
    X.append(features_scaled[i:i + sequence_length])
    y.append(target_scaled[i + sequence_length:
                          i + sequence_length + forecast_horizon])
```

---

## Outputs Generados

- Modelos entrenados (`.keras` y `.pth`)
- Gráficos de entrenamiento (pérdida y MAE)
- Visualizaciones de predicciones
- Predicciones futuras
- Métricas de evaluación (MAE, MSE, RMSE, R², MAPE)

---

## En Resumen

Tu modelo híbrido CNN-LSTM es como tener:
- Un **analista local** (CNN) que busca patrones en ventanas pequeñas de tiempo
- Un **historiador** (LSTM) que recuerda toda la historia y entiende contexto

Juntos predicen consumo de energía con mejor precisión que cualquiera por separado.


# CNN preentrenadas



# Metricas
- mae: mean absolute error. Esta métrica puede ser util cuando la ganancia y la pérdida se compensan, asi se puede tener una idea de cuanto se pierde (tanto por arriba como por bajo)
