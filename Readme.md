# 🔋 Predicción de Demanda de Energía - Comparación de Modelos

## 📋 Objetivo

Analizar y comparar la performance de diferentes modelos de Machine Learning y Deep Learning para predecir la demanda de energía, evaluando su precisión, eficiencia y capacidad de generalización.

## 📊 Dataset

- **Fuente**: Datos de consumo energético con variables exógenas
- **Variables**:
  - `consumo`: Variable objetivo (demanda de energía)
  - `potencia_pico`: Capacidad de generación solar
  - `temp_media_gba`: Temperatura media del Gran Buenos Aires
  - `fecha`: Timestamp para series temporales

## 🏗️ Estructura del Proyecto

```
├── cnn/
│   ├── runs/                 # Carpeta con la informacion de todas las corridas
│   ├── cnn_model.ipynb       # Modelo CNN-1D
│   └── *.pth                 # Modelos entrenados
├── data/
│   ├── data.csv              # Dataset original
│   ├── train_data.csv        # Datos de entrenamiento
│   ├── val_data.csv          # Datos de validación
│   └── test_data.csv         # Datos de prueba
├── hibrido/
│   ├── cnn_lstm_pytorch.py   # Modelo CNN-LSTM
│   └── *.pth                 # Modelos entrenados
├── plots/
│   └── plots.ipynb           # Visualizaciones comparativas de los 4 modelos entrenados
├── prophet/
│   └── prophet_model.ipynb   # Modelo Prophet con regresores
├── transformer/
│   ├── runs/                 # Carpeta con la informacion de todas las corridas
│   └── transformer_encoder_only.ipynb   # Modelo Prophet con regresores
└── README.md
```

## 📈 Proceso de Desarrollo

1. **📊 Preparación de Datos**
   - División temporal (70% train, 15% val, 15% test)
   - Normalización y escalado
   - Creación de secuencias para modelos de DL

2. **🏗️ Construcción de Modelos**
   - Definición de arquitecturas
   - Configuración de hiperparámetros
   - Incorporación de variables exógenas

3. **🎯 Entrenamiento**
   - Optimización de pesos
   - Early stopping y regularización

4. **📋 Evaluación**
   - Métricas de precisión (MSE)
   - Análisis de residuos
   - Visualizaciones comparativas