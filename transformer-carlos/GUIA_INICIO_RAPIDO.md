# 🚀 Guía de Inicio Rápido - Transformer para Forecasting de Temperatura

## Descripción General

Este proyecto implementa un **modelo Transformer** desde cero para predicción de temperatura usando datos históricos. El modelo combina la poderosa arquitectura de transformers con técnicas modernas de deep learning.

## 📂 Estructura de Archivos

```
transformer-carlos/
├── temperatura_transformer.ipynb      # ⭐ PRINCIPAL: Notebook completo del modelo
├── comparacion_modelos.ipynb          # Comparación con otros métodos (Naive, MA, etc.)
├── predict.py                         # Script para hacer predicciones rápidas
├── config.json                        # Configuración del modelo
├── README.md                          # Documentación detallada
├── GUIA_INICIO_RAPIDO.md             # Este archivo
└── best_transformer_model.pth         # Pesos del modelo (se genera al entrenar)
```

## ⚡ Inicio Rápido (3 pasos)

### Paso 1: Abre el Notebook Principal
```bash
jupyter notebook temperatura_transformer.ipynb
```

### Paso 2: Ejecuta las celdas en orden
- Sección 1: Carga de librerías
- Sección 2: Arquitectura del Transformer
- Sección 3: Preparación de datos
- Sección 4: Entrenamiento
- Sección 5: Evaluación

### Paso 3: Visualiza los resultados
Automáticamente se generarán gráficos con:
- Pérdida de entrenamiento
- Predicciones vs valores reales
- Análisis de errores
- Predicción futura

## 📊 Características Principales

### ✅ Lo que Obtendrás:

1. **Modelo entrenado** con pesos guardados
2. **6 visualizaciones** automáticas
3. **Métricas** de desempeño (RMSE, MAE, R², etc.)
4. **Predicciones futuras** (72 pasos)
5. **Análisis de errores** detallado

### 📈 Métricas Calculadas:

- **MSE** - Error cuadrático medio
- **RMSE** - Raíz del error cuadrático medio
- **MAE** - Error absoluto medio
- **R²** - Coeficiente de determinación
- **MAPE** - Error porcentual absoluto medio

## 🔧 Uso del Script de Predicción

Para hacer predicciones sin ejecutar el notebook:

```bash
# Predicción básica
python predict.py

# Con visualización
python predict.py --visualize

# Predicción más larga
python predict.py --steps 48 --visualize

# Especificar datos
python predict.py --data-path ../data/test_data.csv --steps 24

# Guardar predicciones
python predict.py --output mis_predicciones.csv
```

**Opciones disponibles:**
```bash
--model-path          Ruta al modelo entrenado (default: best_transformer_model.pth)
--data-path           Ruta a los datos (default: ../data/test_data.csv)
--temp-column         Nombre de columna de temperatura (auto-detectado)
--steps               Pasos a predecir (default: 24)
--visualize           Mostrar gráfico (flag)
--output              Archivo de salida CSV (default: predictions.csv)
```

## 🎓 Entender el Modelo

### Arquitectura Transformer

```
Entrada (48 pasos de tiempo)
        ↓
    Embedding
        ↓
Codificación Posicional
        ↓
Transformer Encoder (3 capas)
    ├─ Multi-Head Attention (4 heads)
    └─ Feed Forward Network
        ↓
    Decoder (Red Neuronal)
        ↓
Salida (24 predicciones)
```

### Parámetros Clave:

| Parámetro | Valor | Descripción |
|-----------|-------|-------------|
| `seq_len` | 48 | Pasos históricos a usar |
| `pred_len` | 24 | Pasos futuros a predecir |
| `d_model` | 64 | Dimensión del modelo |
| `nhead` | 4 | Número de heads de atención |
| `num_layers` | 3 | Capas del transformer |
| `dim_feedforward` | 256 | Unidades en feed-forward |

## 📉 Interpretar Resultados

### Gráficos Generados:

1. **training_loss.png**
   - Muestra convergencia del modelo
   - Loss debe disminuir con el tiempo
   - Validación loss es lo más importante

2. **predictions.png**
   - Compara predicciones vs valores reales
   - En 3 gráficos: train, val, test
   - Mejor si predicciones siguen la tendencia

3. **scatter_predictions.png**
   - Cada punto es una predicción
   - Debe estar cercano a la línea roja (predicción perfecta)
   - Mayor dispersión = peor desempeño

4. **future_prediction.png**
   - Predicción para los próximos 72 pasos
   - Muestra extrapolación del modelo
   - Útil para forecasting real

5. **error_analysis.png**
   - Histogramas de errores
   - Q-Q plots para normalidad
   - Simétrico = mejor

## 🔄 Comparar con Otros Modelos

Ejecuta el notebook de comparación:

```bash
jupyter notebook comparacion_modelos.ipynb
```

Compara automáticamente con:
- Naive (repetir último valor)
- Seasonal Naive (patrón estacional)
- Moving Average (promedio móvil)

## 📝 Modificar el Modelo

Para experimentar con diferentes arquitecturas:

```python
# En el notebook, cambia los parámetros:
model = TemperatureTransformer(
    d_model=128,          # Más grande = más complejo
    nhead=8,              # Más heads = más análisis
    num_layers=4,         # Más capas = más profundo
    dim_feedforward=512,  # Más unidades
    seq_len=96,           # Más contexto histórico
    pred_len=48           # Predicciones más largas
)

# Ajustar entrenamiento
epochs = 200            # Más épocas
learning_rate = 0.0005  # Learning rate más bajo
batch_size = 16         # Batch más pequeño
```

## 🐛 Solucionar Problemas

### Error: "No module named 'torch'"
```bash
pip install torch torchvision torchaudio
```

### Error: "CUDA not available"
- El código automáticamente usa CPU si GPU no está disponible
- Sin embargo, el entrenamiento será más lento

### Predicciones mala calidad
1. Aumentar `epochs`
2. Cambiar `learning_rate`
3. Aumentar `seq_len` para más contexto
4. Usar datos más limpios

### Memoria insuficiente
- Reducir `batch_size` (ej: 16, 8)
- Reducir `d_model` (ej: 32)
- Usar CPU en lugar de GPU

## 💾 Guardar y Cargar Modelo

```python
# El notebook guarda automáticamente:
torch.save(model.state_dict(), 'best_transformer_model.pth')

# Para cargar:
model.load_state_dict(torch.load('best_transformer_model.pth'))
model.eval()

# Hacer predicciones
with torch.no_grad():
    output = model(input_tensor)
```

## 📚 Recursos Adicionales

- **Atención (Attention)**: https://arxiv.org/abs/1706.03762
- **Transformers**: https://huggingface.co/transformers/
- **PyTorch**: https://pytorch.org/
- **Time Series**: https://paperswithcode.com/area/time-series

## ✨ Características Avanzadas

### 1. Ensemble (Combinar predicciones)
```python
pred_final = (transformer_pred * 0.7 + ma_pred * 0.3)
```

### 2. Transfer Learning
```python
# Usar pesos pre-entrenados como inicio
model.load_state_dict(torch.load('best_transformer_model.pth'))
# Reentrenar con nuevos datos
```

### 3. Predicción Iterativa
```python
# Predecir múltiples pasos adelante
# usando predicciones previas como entrada
```

## 🎯 Próximos Pasos

1. ✅ Ejecutar el notebook principal
2. ✅ Entender las métricas
3. ✅ Ejecutar comparación con baselines
4. ✅ Hacer predicciones con `predict.py`
5. ✅ Experimentar con parámetros
6. ✅ Aplicar a tus propios datos

## 📧 Soporte

Para dudas o reportar problemas:
- Revisar el README.md para más detalles
- Checar configuración en config.json
- Validar datos de entrada
- Revisar logs de entrenamiento

---

**¡Listo para empezar!** 🚀

Ejecuta `jupyter notebook temperatura_transformer.ipynb` y comienza.

Maestría en IA • Noviembre 2024
