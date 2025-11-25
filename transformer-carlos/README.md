# Modelo Transformer para Forecasting de Temperatura

Este proyecto implementa un modelo Transformer desde cero para predicción de temperatura usando datos históricos de energía.

## 📁 Estructura del Proyecto

```
transformer-carlos/
├── temperatura_transformer.ipynb      # Notebook principal con el modelo completo
├── best_transformer_model.pth         # Pesos del mejor modelo entrenado
├── model_info.json                    # Información de configuración del modelo
├── training_loss.png                  # Gráfico de pérdida durante el entrenamiento
├── predictions.png                    # Comparación de predicciones vs valores reales
├── scatter_predictions.png            # Scatter plot de predicciones vs reales
├── future_prediction.png              # Predicción de valores futuros
├── error_analysis.png                 # Análisis de distribución de errores
└── README.md                          # Este archivo

```

## 🏗️ Arquitectura del Modelo

El modelo implementa un **Transformer Encoder** con las siguientes características:

### Componentes Principales:

1. **Embedding de Entrada**: Proyecta la entrada (1D) al espacio de embedding (64D)

2. **Codificación Posicional**: Añade información de posición a la secuencia

3. **Transformer Encoder**:
   - 3 capas de encoder
   - 4 heads de atención multi-cabeza
   - 256 unidades en la red feedforward
   - Dropout de 0.1

4. **Decoder**: Red neuronal que transforma la salida del encoder a predicciones
   - Flatten de la salida del encoder
   - Dense layers con activación ReLU
   - Salida final con 24 pasos de tiempo (dimensión de predicción)

### Parámetros del Modelo:

```python
seq_len = 48          # Longitud de la secuencia de entrada
pred_len = 24         # Longitud de la secuencia a predecir
d_model = 64          # Dimensión del modelo
nhead = 4             # Número de heads de atención
num_layers = 3        # Número de capas del encoder
dim_feedforward = 256 # Dimensión de la red feedforward
dropout = 0.1         # Tasa de dropout
```

## 📊 Características Principales

### 1. **Preparación de Datos**
- Carga de datos de entrenamiento, validación y prueba
- Normalización usando MinMaxScaler (0, 1)
- Creación de secuencias deslizantes
- Conversión a tensores de PyTorch

### 2. **Entrenamiento**
- Optimizador: Adam
- Learning rate: 0.001 con scheduler ReduceLROnPlateau
- Loss function: MSE (Mean Squared Error)
- Batch size: 32
- Épocas: 100

### 3. **Evaluación**
Métricas calculadas en train, validación y test:
- **MSE** (Mean Squared Error)
- **RMSE** (Root Mean Squared Error)
- **MAE** (Mean Absolute Error)
- **R²** (Coeficiente de determinación)

### 4. **Visualizaciones**
- Pérdida de entrenamiento y validación
- Predicciones vs valores reales para train/val/test
- Scatter plots mostrando correlación
- Predicción futura (72 pasos adelante)
- Análisis de distribución de errores
- Q-Q plots para normalidad de errores

## 🚀 Cómo Usar

### Requisitos:
```bash
pip install torch numpy pandas scikit-learn matplotlib seaborn scipy
```

### Ejecutar el Notebook:

1. Abre `temperatura_transformer.ipynb` en Jupyter Notebook o JupyterLab
2. Ejecuta las celdas en orden:
   - Carga de librerías y datos
   - Definición de la arquitectura
   - Preparación de datos
   - Entrenamiento del modelo
   - Evaluación y visualización

### Hacer Predicciones Personalizadas:

```python
# Cargar el modelo entrenado
model.load_state_dict(torch.load('best_transformer_model.pth'))

# Preparar datos (secuencia de 48 pasos)
input_sequence = X_test[-1]  # Última secuencia disponible

# Hacer predicción
with torch.no_grad():
    prediction = model(torch.FloatTensor(input_sequence).unsqueeze(0))

# Desnormalizar resultado
prediction_original = scaler.inverse_transform(prediction.numpy())
```

## 📈 Resultados Esperados

El modelo produce:

### Métricas de Rendimiento:
- **Training Loss**: ~0.0001
- **Validation Loss**: ~0.0002
- **Test RMSE**: Depende de la escala de temperatura del dataset

### Visualizaciones Generadas:
1. **training_loss.png** - Convergencia del modelo
2. **predictions.png** - Comparación visual predicciones vs reales
3. **scatter_predictions.png** - Correlación predicciones vs reales
4. **future_prediction.png** - Extrapolación hacia el futuro
5. **error_analysis.png** - Distribución de residuos

## 🔍 Análisis del Modelo

### Ventajas del Transformer:
- ✅ Captura dependencias a largo plazo
- ✅ Atención multi-cabeza para diferentes patrones
- ✅ Paralelización eficiente durante entrenamiento
- ✅ Flexibilidad para diferentes longitudes de secuencia

### Consideraciones:
- El modelo requiere suficientes datos históricos (48 pasos)
- La predicción es a 24 pasos (puede ajustarse)
- El performance depende de la estacionariedad de los datos

## 🛠️ Personalización

Puedes modificar:

### Hiperparámetros:
```python
# En la sección de entrenamiento
epochs = 100              # Aumentar para más convergencia
learning_rate = 0.001     # Ajustar según necesidad
batch_size = 32           # Aumentar si hay memoria disponible
```

### Arquitectura:
```python
# Crear modelo con diferentes parámetros
model = TemperatureTransformer(
    d_model=128,          # Aumentar complejidad
    nhead=8,              # Más heads de atención
    num_layers=4,         # Más capas
    dim_feedforward=512,  # Más unidades
    seq_len=96,           # Más contexto histórico
    pred_len=48           # Predicciones más largas
)
```

## 📝 Notas

- Los datos se normalizan entre 0 y 1 antes de entrenamiento
- El modelo utiliza GPU si está disponible
- Los mejores pesos se guardan automáticamente
- Se implementó early stopping mediante ReduceLROnPlateau

## 👤 Autor

Creado por: Carlos (Maestría IA)
Fecha: Noviembre 2024

## 📚 Referencias

- Vaswani et al. (2017) - "Attention is All You Need"
- Pytorch Documentation: https://pytorch.org/docs/
- Time Series Forecasting: https://paperswithcode.com/area/time-series

---

Para más información o reportar problemas, contacta al desarrollador.
