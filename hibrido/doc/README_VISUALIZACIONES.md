# Visualizaciones de la Arquitectura CNN-LSTM

Este directorio contiene un conjunto completo de herramientas para visualizar y analizar la arquitectura del modelo CNN-LSTM para forecasting de energía.

## Contenido

### Diagramas Visuales

1. **`arquitectura_cnn_lstm.png`** (997 KB) - DIAGRAMA PRINCIPAL
   - Diagrama detallado con todas las capas
   - Dimensiones de entrada/salida de cada capa
   - Flujo de datos de entrada a salida
   - Códigos de color por tipo de capa
   - Leyenda con tipos de capas
   - Información estadística del modelo
   - Descripción de bloques

2. **`analisis_arquitectura_cnn_lstm.png`** (854 KB) - ANÁLISIS DETALLADO
   - Gráfico de barras: parámetros por capa
   - Pie chart: distribución de parámetros por tipo
   - Flujo de dimensiones ASCII
   - Tabla de información general
   - Métricas del modelo

3. **`arquitectura_cnn_lstm_graphviz.png`** (75 KB) - FLUJO DE DATOS
   - Diagrama técnico compacto
   - Representación de flujo de datos
   - Conexiones entre operaciones
   - Colores para diferentes tipos de capas

### Scripts Ejecutables

1. **`visualizar_arquitectura_cnn_lstm.py`** (13 KB)
   - Genera el diagrama principal con matplotlib
   - Crea visualización detallada con todas las capas
   - Muestra dimensiones y flujo de datos
   - Ejecutable independientemente

2. **`analizar_arquitectura_cnn_lstm.py`** (11 KB)
   - Analiza los parámetros del modelo
   - Genera gráficos de distribución
   - Crea tablas CSV de información
   - Ejecutable independientemente

3. **`visualizar_arquitectura_graphviz.py`** (4.2 KB)
   - Genera diagrama con Graphviz
   - Crea código DOT editable
   - Ejecutable independientemente

4. **`generar_diagramas_arquitectura.py`** (4.3 KB) - MAESTRO
   - Ejecuta todos los scripts anteriores
   - Genera un resumen completo
   - Recomendado para regenerar todas las visualizaciones

### Datos y Metadatos

1. **`parametros_por_capa.csv`**
   - Detalles técnicos de cada capa
   - Canales de entrada/salida
   - Tamaño del kernel
   - Número de parámetros por capa

2. **`resumen_modelo.csv`**
   - Resumen de métricas generales
   - Total de parámetros
   - Dimensiones entrada/salida
   - Información de arquitectura

3. **`arquitectura_cnn_lstm.dot`**
   - Código Graphviz puro
   - Editable en editores de texto
   - Generatable a diferentes formatos

### Documentación

1. **`ARQUITECTURA_CNN_LSTM.md`**
   - Descripción técnica completa
   - Especificaciones detalladas
   - Explicación de cada bloque
   - Regularización y optimización

2. **`README_VISUALIZACIONES.md`** (este archivo)
   - Guía de contenidos
   - Instrucciones de uso
   - Interpretación de diagramas

## Cómo Usar

### Opción 1: Ver los Diagramas Existentes
Simplemente abra cualquiera de los archivos PNG con un visor de imágenes:
```bash
open arquitectura_cnn_lstm.png                    # macOS
# o
xdg-open arquitectura_cnn_lstm.png               # Linux
# o
start arquitectura_cnn_lstm.png                  # Windows
```

### Opción 2: Regenerar todas las Visualizaciones
```bash
python generar_diagramas_arquitectura.py
```

### Opción 3: Generar una Visualización Específica
```bash
# Solo el diagrama principal
python visualizar_arquitectura_cnn_lstm.py

# Solo análisis de parámetros
python analizar_arquitectura_cnn_lstm.py

# Solo diagrama Graphviz
python visualizar_arquitectura_graphviz.py
```

## Interpretación de los Diagramas

### Diagrama Principal (`arquitectura_cnn_lstm.png`)

**Estructura:**
- Entrada en la parte superior
- Flujo descendente a través de los bloques
- Salida en la parte inferior
- Flechas verdes indican flujo principal

**Colores de Capas:**
- Azul claro: Convolucionales (Conv1d)
- Verde: LSTM
- Rosa: Capas Densas (Linear)
- Amarillo: Activaciones y Transposes
- Naranja: Dropout
- Gris: BatchNormalization

**Cómo Leer las Cajas:**
```
┌─────────────────────────────┐
│ Nombre de Capa              │
│ Operación(entrada→salida)   │
│ (batch, dim1, dim2)         │
└─────────────────────────────┘
```

### Análisis de Parámetros (`analisis_arquitectura_cnn_lstm.png`)

**Sección 1: Gráfico de Barras**
- Muestra cuántos parámetros tiene cada capa
- Las capas LSTM y Conv1d tienen la mayoría
- Ordenadas de más a menos parámetros

**Sección 2: Pie Chart**
- Porcentaje de parámetros por tipo de capa
- Conv1d: 57.5% (extracción de características)
- LSTM: 39.2% (modelado temporal)
- Linear: 2.7% (proyección final)

**Sección 3: Flujo de Dimensiones**
- Muestra cómo cambian las dimensiones
- De entrada 30x25 a salida 1
- Paso a paso a través del modelo

### Diagrama Graphviz (`arquitectura_cnn_lstm_graphviz.png`)

**Estructura:**
- Flujo de arriba hacia abajo
- Cada nodo es una operación
- Flechas muestran conexiones
- Compacto y técnico

**Lectura:**
- Siga las flechas de entrada a salida
- Los colores indican el tipo de operación
- Dimensiones están entre paréntesis

## Estadísticas Clave

### Modelo
- **Total de parámetros:** 158,593
- **Parámetros entrenables:** 158,593
- **Capas totales:** 16

### Estructura
- **Entrada:** (batch, 30, 25) - 30 días con 25 características
- **CNN Block 1:** Reduce secuencia 30→15, expande canales 25→64
- **CNN Block 2:** Reduce secuencia 15→7, expande canales 64→128
- **LSTM Block:** Procesa 128 características en 7 timesteps
- **Dense Block:** Proyecta 32 características a 1 predicción
- **Salida:** (batch, 1) - Una predicción por muestra

### Distribución de Parámetros
```
Conv1d:    91,200 (57.5%)
LSTM:      62,208 (39.2%)
Linear:     4,225 (2.7%)
BatchNorm:    960 (0.6%)
```

## Regularización

El modelo implementa múltiples técnicas anti-overfitting:

1. **Dropout**
   - CNN/LSTM: 0.4 (desactiva 40% de neuronas)
   - Dense: 0.5 (desactiva 50% de neuronas)

2. **Batch Normalization**
   - Después de cada Conv1d
   - Después de cada capa Linear
   - Estabiliza entrenamiento

3. **L2 Regularization**
   - weight_decay = 1e-4
   - Penaliza pesos grandes

4. **Early Stopping**
   - Monitorea validación loss
   - Paciencia: 5 épocas
   - Carga mejor modelo

## Archivos CSV

### parametros_por_capa.csv
```
Layer,Type,In Channels,Out Channels,Parameters
conv1,Conv1d,25,64,4864
bn1,BatchNorm1d,64,64,128
...
```

Útil para:
- Analizar parámetros por capa
- Importar en Excel o análisis de datos
- Auditoría de arquitectura

### resumen_modelo.csv
```
Métrica,Valor
Total Parámetros,158593
Parámetros Entrenables,158593
...
```

## Código DOT (Graphviz)

El archivo `arquitectura_cnn_lstm.dot` contiene el código Graphviz puro. Puede:

1. **Editarse en un editor de texto**
2. **Regenerarse en diferentes formatos:**
   ```bash
   # A PDF
   dot -Tpdf arquitectura_cnn_lstm.dot -o arquitectura.pdf

   # A SVG
   dot -Tsvg arquitectura_cnn_lstm.dot -o arquitectura.svg

   # A PNG
   dot -Tpng arquitectura_cnn_lstm.dot -o arquitectura.png
   ```

## Requisitos

Para ejecutar los scripts:
```bash
pip install torch matplotlib graphviz pandas numpy
```

## Troubleshooting

**Problema:** El script de Graphviz falla
**Solución:** Instale graphviz del sistema
```bash
# macOS
brew install graphviz

# Ubuntu/Debian
sudo apt-get install graphviz

# Windows
# Descargue desde https://graphviz.org/download/
```

**Problema:** Los gráficos matplotlib se ven pequeños
**Solución:** Abra el PNG con zoom para ver los detalles

**Problema:** ImportError: No module named 'graphviz'
**Solución:** El script instalará automáticamente, o ejecute manualmente:
```bash
pip install graphviz
```

## Preguntas Frecuentes

### P: ¿Por qué tiene 158,593 parámetros?
R: Principalmente en CNN (91K) e LSTM (62K). Distribuidos entre:
- Conv1d: filtros y sesgos
- LSTM: puertas internas (input, forget, output, cell)
- Linear: matrices de pesos y sesgos

### P: ¿Por qué reduce la secuencia temporal?
R: MaxPooling reduce de 30→15→7:
- Reduce computación (menos timesteps)
- Extrae características de mayor escala
- Mejora generalización

### P: ¿Por qué 25 características de entrada?
R: Incluye:
- 6 características originales (consumo, temperatura, etc.)
- 15 características derivadas (lags, rolling stats, cíclicas)
- 4 características encoding (tipo día, mes, etc.)

### P: ¿Puedo modificar la arquitectura?
R: Sí, edite la clase `CNNLSTMModel` en `cnn_lstm.ipynb`:
- Cambiar números de canales
- Añadir/quitar capas
- Modificar tamaños de kernel
- Los diagramas se regenerarán automáticamente

## Referencias

- Diagrama principal: matplotlib
- Análisis: PyTorch + Pandas
- Diagrama Graphviz: Graphviz + Python
- Documentación: Markdown

## Autor

Generado automáticamente por los scripts de visualización.
Basado en la arquitectura CNN-LSTM implementada en PyTorch.

## Licencia

Estos scripts y visualizaciones están disponibles para uso educativo y de investigación.

---

Para más información, consulte `ARQUITECTURA_CNN_LSTM.md`
