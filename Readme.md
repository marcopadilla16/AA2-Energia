### Objetivo; 

Analizar la perfomance de diferentes modelos para predecir la demanda de energia

### Referencias: 
 - Monash Time Series Repository
 - Unified Long Horizon Time Series Benchmark de MIMUW.


### Proceso común (??) de construcción

1️⃣ Separación: División temporal
2️⃣ Features: Definir target + exógenas	(crear lags, calendarios)
3️⃣ Modelos: construir arquitecturas (Prophet, Híblido, Transformers)
4️⃣ Entrenamiento: Optimizar pesos
5️⃣ Validación:	Evaluar precisión (métricas y visualización)
6️⃣ Interpretación:	Explicar el modelo (ver Metrica para comparar)
7️⃣ Despliegue:	Predicción continua	exportar, monitorear ????
8️⃣ Documentación: Reproducibilidad	registro y limpieza  ????



### Prophet





### Hibrido: 

- CNN-LSTM 
- Intervalos de confianza?



### Transformers

- Temporal Fusion Transformer (TFT)
- Informer / Autoformer / PatchTST
- Transformer Encoder–Decoder puro (PyTorch)



### Metrica para comparar

- RMSE (Ver que modelo es mejor) 
- MAE  (Ver cuanto se aleja de la realidad)
- MAPE (% de error medio absoluto)
- *REVISAR*:
- Precisión: MAE, RMSE, SMAPE, MASE
- Forma temporal: DTW, Theil’s U, Correlación
- Probabilística: Pinball Loss, CRPS, Coverage
- Eficiencia: Tiempo, memoria, parámetros
- Interpretabilidad: Atención, importancia de variables