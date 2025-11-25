# Índice de Documentación - Modelo CNN-LSTM Híbrido

Bienvenido a la documentación completa del modelo CNN-LSTM para forecasting de consumo de energía. Los documentos están organizados por tema para facilitar la navegación.

---

## 📚 Documentación Principal

### 1. **README.md**
**Punto de inicio recomendado**
- Descripción general del proyecto
- Estructura del repositorio
- Instrucciones de ejecución básicas

### 2. **PREPROCESAMIENTO.md**
**Procesamiento de datos y feature engineering**
- Carga y conversión de datos
- Codificación de variables categóricas
- Ingeniería de características (temporales, cíclicas, lags, rolling stats)
- Creación de secuencias temporales
- División de datos train/val/test
- Prevención de data leakage
- Listado completo de 32 features utilizadas

### 3. **PARAMETROS_ARQUITECTURA.md**
**Análisis detallado de parámetros del modelo**
- Definición de parámetros (pesos + sesgos)
- Estructura de parámetros por capa (Conv1d, LSTM, Linear, BatchNorm)
- Distribución total de ~157,000 parámetros
- Explicación de kernel size y kernel como detectores de patrones
- Cómo los kernels funcionan en series de tiempo
- Impacto de parámetros en entrenamiento

### 4. **ARQUITECTURA_CNN_LSTM.md**
**Diseño y componentes de la arquitectura**
- Estructura del modelo CNN-LSTM
- Componentes principales (Capas CNN, LSTM, Fully Connected)
- Flujo de datos a través del modelo
- Justificación de cada componente

---

## 📊 Documentación sobre Shuffle y Series Temporales

### 5. **TEORIA_SHUFFLE_SERIES_TEMPORALES.md**
**Fundamento teórico sobre shuffling en series temporales**
- ¿Por qué NO shufflear datos temporales?
- Propiedades de series de tiempo
- Impacto del shuffle en autocorrelación
- Casos donde el shuffle es problemático

### 6. **README_SHUFFLE_ANALYSIS.md**
**Análisis práctico de shuffle vs no-shuffle**
- Comparativa experimental
- Resultados de entrenamiento con/sin shuffle
- Recomendaciones basadas en empirismo

### 7. **INDEX_SHUFFLE_ANALYSIS.md**
**Índice de análisis sobre shuffling**
- Referencias cruzadas de documentos relacionados
- Preguntas frecuentes sobre shuffle

### 8. **EVALUACION_EMPIRICA_SHUFFLE.md**
**Evaluación empírica completa del shuffle**
- Experimentos realizados
- Métricas de evaluación
- Conclusiones estadísticas

### 9. **CHEAT_SHEET_SHUFFLE.md**
**Referencia rápida sobre shuffle**
- Resumen ejecutivo
- Decisión rápida: shuffle o no
- Reglas prácticas

---

## 📸 Visualizaciones y Análisis

### 10. **README_VISUALIZACIONES.md**
**Guía de visualizaciones disponibles**
- Análisis de arquitectura (gráficos)
- Distribución de parámetros
- Flujo de datos en el modelo

---

## 📖 Referencias Académicas

### 11. **TABLA_REFERENCIAS_ACADEMICAS.md**
**Referencias bibliográficas**
- Papers científicos relacionados
- Teoría de CNN y LSTM
- Métodos de forecasting en series de tiempo
- Normalizacion y preprocesamiento

---

## 🗂️ Organización por Tema

### Para Entender el Preprocesamiento
1. PREPROCESAMIENTO.md (completo)
2. Ver sección "Estructura Final de Features" para listado de 32 features

### Para Entender la Arquitectura
1. ARQUITECTURA_CNN_LSTM.md (visión general)
2. PARAMETROS_ARQUITECTURA.md (detalles técnicos)
3. README_VISUALIZACIONES.md (gráficos)

### Para Entender el Training
1. PREPROCESAMIENTO.md → Sección 7 (División de datos)
2. TEORIA_SHUFFLE_SERIES_TEMPORALES.md (por qué no shufflear)
3. EVALUACION_EMPIRICA_SHUFFLE.md (resultados)

### Para Decisiones Rápidas
- CHEAT_SHEET_SHUFFLE.md (si necesitas decidir rápido)
- GUIA_RAPIDA.txt (en la carpeta padre)

---

## 🔑 Conceptos Clave Explicados

### En PREPROCESAMIENTO.md
- **Markov Property**: El futuro depende del pasado solo a través del presente
- **Autocorrelación**: Valores correlacionados con valores pasados
- **Takens Theorem**: Reconstrucción de dinámicas con embeddings
- **120-day sequence**: Por qué esta longitud específica

### En PARAMETROS_ARQUITECTURA.md
- **Parámetros**: Pesos (W) + Sesgos (b) aprendibles
- **Kernel Size**: Número de elementos procesados simultáneamente
- **Kernels como detectores**: 64 especializados en diferentes patrones
- **Kernel vs Hiperparámetro**: Cuál es la diferencia

### En TEORIA_SHUFFLE_SERIES_TEMPORALES.md
- **Propiedad Markoviana**: Por qué importa el orden
- **Autocorrelación rota**: Qué pasa si shuffleamos
- **Data leakage temporal**: Información del futuro en pasado

---

## 📋 Resumen de Archivos

| Archivo | Tipo | Tamaño | Propósito |
|---------|------|--------|----------|
| README.md | Intro | Pequeño | Punto de inicio |
| PREPROCESAMIENTO.md | Técnico | Grande | Features y datos |
| PARAMETROS_ARQUITECTURA.md | Técnico | Grande | Parámetros del modelo |
| ARQUITECTURA_CNN_LSTM.md | Técnico | Mediano | Diseño del modelo |
| TEORIA_SHUFFLE_SERIES_TEMPORALES.md | Teórico | Mediano | Fundamento shuffle |
| README_SHUFFLE_ANALYSIS.md | Empírico | Mediano | Resultados experimentales |
| EVALUACION_EMPIRICA_SHUFFLE.md | Análisis | Mediano | Evaluación detallada |
| CHEAT_SHEET_SHUFFLE.md | Referencia | Pequeño | Resumen rápido |
| README_VISUALIZACIONES.md | Visual | Mediano | Gráficos y análisis |
| TABLA_REFERENCIAS_ACADEMICAS.md | Referencias | Mediano | Bibliografía |

---

## 🚀 Cómo Usar Esta Documentación

### Para Principiantes
1. Lee **README.md** (visión general)
2. Lee **ARQUITECTURA_CNN_LSTM.md** (componentes)
3. Lee **PREPROCESAMIENTO.md** (datos)

### Para Desarrollo
1. **PREPROCESAMIENTO.md** → Implementar feature engineering
2. **PARAMETROS_ARQUITECTURA.md** → Entender parámetros
3. **TEORIA_SHUFFLE_SERIES_TEMPORALES.md** → Entrenar correctamente

### Para Troubleshooting
- **CHEAT_SHEET_SHUFFLE.md** → Decisiones rápidas
- **EVALUACION_EMPIRICA_SHUFFLE.md** → Comparativas detalladas
- **README_VISUALIZACIONES.md** → Ver gráficos de análisis

---

## 📞 Preguntas Frecuentes

**¿Por qué 32 features en total?**
→ Ver PREPROCESAMIENTO.md, Sección 8 y 12

**¿Cuántos parámetros tiene el modelo?**
→ Ver PARAMETROS_ARQUITECTURA.md, ~157,000

**¿Por qué SEQUENCE_LENGTH = 120?**
→ Ver PREPROCESAMIENTO.md, Sección 6.2

**¿Qué es un kernel?**
→ Ver PARAMETROS_ARQUITECTURA.md, Sección "Visualización de Parámetros en una Capa Conv1d"

**¿Debo shufflear mis datos?**
→ Ver CHEAT_SHEET_SHUFFLE.md para respuesta rápida
→ Ver TEORIA_SHUFFLE_SERIES_TEMPORALES.md para detalles

**¿Cómo se previene data leakage?**
→ Ver PREPROCESAMIENTO.md, Sección 9

---

**Última actualización**: 25 de Noviembre, 2025
