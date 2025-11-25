# Arquitectura del Modelo CNN-LSTM para Forecasting de Energía

## Descripción General

Este documento describe la arquitectura del modelo híbrido **CNN-LSTM** desarrollado para el forecasting de consumo de energía en Argentina. El modelo combina dos tipos de redes neuronales:

- **CNN (Convolutional Neural Networks)**: Para extraer patrones temporales locales
- **LSTM (Long Short-Term Memory)**: Para capturar dependencias temporales a largo plazo

## Visualizaciones Disponibles

### 1. Diagrama Detallado (`arquitectura_cnn_lstm.png`)
Muestra cada capa del modelo con:
- Dimensiones de entrada/salida
- Tipos de capa
- Conexiones entre bloques
- Valores de dropout y parámetros

### 2. Análisis de Parámetros (`analisis_arquitectura_cnn_lstm.png`)
Contiene:
- Gráfico de distribución de parámetros por capa
- Pie chart de parámetros por tipo de capa
- Flujo completo de dimensiones
- Información general del modelo

### 3. Diagrama de Flujo (`arquitectura_cnn_lstm_graphviz.png`)
Representación técnica con:
- Flujo de datos de entrada a salida
- Colores para diferentes tipos de capas
- Conexiones explícitas entre operaciones

## Especificaciones Técnicas

### Entrada
```
Shape: (batch_size, 30, 25)
├─ batch_size: Número de muestras procesadas simultáneamente
├─ 30: Longitud de la secuencia temporal (30 días históricos)
└─ 25: Número de características por timestep
```

### CNN Block 1
Extrae patrones locales en los datos temporales
```
Input: (batch, 30, 25)
├─ Conv1d(25→64, kernel=3, padding=1) + ReLU + BatchNorm
│  └─ Output: (batch, 64, 30) - Extrae 64 características
├─ Conv1d(64→64, kernel=3, padding=1) + ReLU + BatchNorm
│  └─ Output: (batch, 64, 30) - Refina características
├─ MaxPool1d(kernel=2)
│  └─ Output: (batch, 64, 15) - Reduce secuencia: 30→15
└─ Dropout(0.4)
   └─ Output: (batch, 64, 15)
```

### CNN Block 2
Refina los patrones extraídos en la primera capa
```
Input: (batch, 64, 15)
├─ Conv1d(64→128, kernel=3, padding=1) + ReLU + BatchNorm
│  └─ Output: (batch, 128, 15) - Aumenta a 128 características
├─ Conv1d(128→128, kernel=3, padding=1) + ReLU + BatchNorm
│  └─ Output: (batch, 128, 15) - Refina características
├─ MaxPool1d(kernel=2)
│  └─ Output: (batch, 128, 7) - Reduce secuencia: 15→7
└─ Dropout(0.4)
   └─ Output: (batch, 128, 7)
```

### LSTM Block
Captura dependencias temporales en la secuencia de datos
```
Input: (batch, 128, 7) → Transpose → (batch, 7, 128)
├─ LSTM(input_size=128, hidden_size=64, num_layers=1)
│  └─ Output: (batch, 7, 64)
│     Cada timestep tiene 64 características ocultas
├─ Dropout(0.4)
│  └─ Output: (batch, 7, 64)
├─ LSTM(input_size=64, hidden_size=32, num_layers=1)
│  └─ Output: (batch, 7, 32)
│     Refina a 32 características
├─ Dropout(0.4)
│  └─ Output: (batch, 7, 32)
└─ Select Last Timestep
   └─ Output: (batch, 32) - Toma solo el último timestep
```

### Dense Block
Proyecta las características aprendidas a la predicción final
```
Input: (batch, 32)
├─ Linear(32→64) + ReLU + BatchNorm
│  └─ Output: (batch, 64)
├─ Dropout(0.5)
│  └─ Output: (batch, 64)
├─ Linear(64→32) + ReLU + BatchNorm
│  └─ Output: (batch, 32)
├─ Dropout(0.5)
│  └─ Output: (batch, 32)
└─ Linear(32→1)
   └─ Output: (batch, 1)
```

### Salida
```
Shape: (batch_size, 1)
├─ Un valor escalar por muestra
└─ Representa la predicción de consumo de energía para el siguiente día (en GWh)
```

## Estadísticas del Modelo

### Parámetros
```
Total de parámetros: 158,593
Parámetros entrenables: 158,593
```

### Distribución de Parámetros por Capa
```
Conv1d layers:    91,200 (57.5%)
LSTM layers:      62,208 (39.2%)
Linear layers:     4,225 (2.7%)
BatchNorm:           960 (0.6%)
```

### Dimensiones Clave
```
Reducción de secuencia:    30 → 15 → 7 → 1 (último timestep)
Expansión de features:     25 → 64 → 128 → 32 → 1
Capas totales:             16
Capas convolucionales:     4
Capas LSTM:                2
Capas Dense:               3
```

## Regularización Contra Overfitting

El modelo implementa múltiples técnicas para evitar sobremuestreo:

### 1. Dropout
```
CNN/LSTM Block:    p=0.4 (40% de probabilidad de desactivación)
Dense Block:       p=0.5 (50% de probabilidad de desactivación)
```

### 2. Batch Normalization
Aplicado después de:
- Cada Conv1d
- Cada capa Linear
- Normaliza distribuciones internas

### 3. L2 Regularization
```
weight_decay = 1e-4 en el optimizador Adam
Penaliza pesos grandes durante el entrenamiento
```

### 4. Early Stopping
```
Monitorea: Validation Loss
Paciencia: 5 épocas sin mejora
Acción: Para el entrenamiento y carga el mejor modelo
```

### 5. Learning Rate Scheduling
```
Estrategia: ReduceLROnPlateau
Factor: 0.5 (reduce 50% de la tasa)
Paciencia: 5 épocas
Aplica cuando validation loss no mejora
```

## Flujo de Datos Completo

```
┌─────────────────────────────────────────────────────────────────┐
│ INPUT: (batch, 30 timesteps, 25 features)                      │
│ 30 días históricos × 25 características por día                │
└────────────────┬────────────────────────────────────────────────┘
                 │ Transpose para CNN
                 ▼
┌─────────────────────────────────────────────────────────────────┐
│ CNN BLOCK 1: Extrae patrones locales                            │
│ Conv(25→64) + Conv(64→64) + MaxPool(30→15)                      │
│ Output: (batch, 64, 15)                                         │
└────────────────┬────────────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────────────┐
│ CNN BLOCK 2: Refina patrones                                    │
│ Conv(64→128) + Conv(128→128) + MaxPool(15→7)                    │
│ Output: (batch, 128, 7)                                         │
└────────────────┬────────────────────────────────────────────────┘
                 │ Transpose para LSTM
                 ▼
┌─────────────────────────────────────────────────────────────────┐
│ LSTM BLOCK: Captura dependencias temporales                     │
│ LSTM(128→64) + LSTM(64→32) + Select Last Timestep               │
│ Output: (batch, 32)                                             │
└────────────────┬────────────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────────────┐
│ DENSE BLOCK: Proyecta a predicción                              │
│ Linear(32→64) + Linear(64→32) + Linear(32→1)                    │
│ Output: (batch, 1)                                              │
└────────────────┬────────────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────────────┐
│ OUTPUT: (batch, 1)                                              │
│ Predicción de consumo de energía para el siguiente día          │
└─────────────────────────────────────────────────────────────────┘
```

## Interpretación de la Arquitectura

### Por qué CNN?
- Extrae patrones locales en las series temporales
- Reduce dimensionalidad de la secuencia mediante pooling
- Menos parámetros que capas fully-connected para entradas grandes
- Eficiente computacionalmente

### Por qué LSTM?
- Captura dependencias a largo plazo en datos temporales
- Mantiene estado (memoria) a través de la secuencia
- Evita problemas de vanishing/exploding gradients
- Ideal para predicciones de series temporales

### Por qué Dense Layers?
- Proyecta características aprendidas a predicción final
- Permite aprendizaje no-lineal adicional
- Batch normalization estabiliza el entrenamiento
- Dropout previene overfitting

## Archivo Ejecutable

Para regenerar estos diagramas, ejecutar:

```bash
python generar_diagramas_arquitectura.py
```

Este script ejecutará automáticamente:
1. `visualizar_arquitectura_cnn_lstm.py` - Diagrama matplotlib
2. `analizar_arquitectura_cnn_lstm.py` - Análisis de parámetros
3. `visualizar_arquitectura_graphviz.py` - Diagrama Graphviz

## Archivos Generados

- `arquitectura_cnn_lstm.png` - Diagrama visual completo
- `analisis_arquitectura_cnn_lstm.png` - Análisis de parámetros
- `arquitectura_cnn_lstm_graphviz.png` - Flujo de datos
- `parametros_por_capa.csv` - Detalles de cada capa
- `resumen_modelo.csv` - Resumen del modelo
- `arquitectura_cnn_lstm.dot` - Código Graphviz editable

## Configuración del Entrenamiento

```python
# Parámetros de entrenamiento
SEQUENCE_LENGTH = 30      # Días históricos
FORECAST_HORIZON = 1      # Predicción 1 día adelante
EPOCHS = 100              # Máximo de épocas
BATCH_SIZE = 32           # Muestras por batch
LEARNING_RATE = 0.001     # Tasa de aprendizaje
PATIENCE = 5              # Early stopping patience
WEIGHT_DECAY = 1e-4       # L2 regularization

# Optimización
Optimizer: Adam
Loss: Mean Squared Error (MSE)
Scheduler: ReduceLROnPlateau
```

## Referencias

- [Long Short-Term Memory Recurrent Neural Networks](https://www.bioinf.jku.at/publications/older/2604.pdf)
- [PyTorch Documentation](https://pytorch.org/docs/stable/)
