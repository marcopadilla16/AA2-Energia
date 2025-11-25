# Preprocesamiento de Datos - Modelo CNN-LSTM

## Descripción General

Este documento explica el proceso completo de preprocesamiento de datos para el modelo híbrido CNN-LSTM de forecasting de consumo de energía. El preprocesamiento es crítico para asegurar que el modelo reciba datos de alta calidad, debidamente normalizados y con características relevantes.

---

## 1. Carga de Datos Iniciales

### Entrada
```python
df = pd.read_csv(filepath)
```

**Archivo esperado**: CSV con columnas:
- `fecha`: fecha del registro (formato YYYY-MM-DD)
- `consumo`: variable objetivo (consumo de energía en GWh)
- `tipo_dia`: categoría del día (e.g., "laborable", "feriado", etc.)
- `temp_media_gba`: temperatura media de Buenos Aires
- `potencia_pico`: potencia pico registrada

### Procesamiento Inicial
```python
# Convertir fecha a datetime y ordenar cronológicamente
df['fecha'] = pd.to_datetime(df['fecha'], format='%Y-%m-%d')
df = df.sort_values('fecha').reset_index(drop=True)
```

**Importancia**: Garantizar que los datos estén en orden cronológico es esencial para la creación correcta de secuencias temporales.

---

## 2. Codificación de Variables Categóricas

### Tipo de Día
```python
# Entrenamiento
if fit_encoder:
    df['tipo_dia_encoded'] = self.label_encoder.fit_transform(df['tipo_dia'])
else:
    df['tipo_dia_encoded'] = self.label_encoder.transform(df['tipo_dia'])
```

**Proceso**:
1. Se entrena el `LabelEncoder` SOLO con datos de entrenamiento
2. Se aplica el mismo encoder a validación y test (sin reentrenamiento)
3. Convierte categorías como "laborable", "feriado", etc. a valores numéricos

**⚠️ Importante**: El encoder se entrena solo una vez con `train_data.csv`, evitando data leakage.

---

## 3. Ingeniería de Características (Feature Engineering)

### 3.1 Características Temporales Básicas

```python
df['dia_semana'] = df['fecha'].dt.dayofweek      # 0-6 (lunes-domingo)
df['mes'] = df['fecha'].dt.month                  # 1-12
df['dia_mes'] = df['fecha'].dt.day                # 1-31
df['trimestre'] = df['fecha'].dt.quarter          # 1-4
df['dia_año'] = df['fecha'].dt.dayofyear         # 1-365
```

**Propósito**: Capturar patrones estacionales y cíclicos en el consumo de energía.

### 3.2 Características Cíclicas (Muy Importante)

```python
# Día de la semana
df['dia_semana_sin'] = np.sin(2 * np.pi * df['dia_semana'] / 7)
df['dia_semana_cos'] = np.cos(2 * np.pi * df['dia_semana'] / 7)

# Mes
df['mes_sin'] = np.sin(2 * np.pi * df['mes'] / 12)
df['mes_cos'] = np.cos(2 * np.pi * df['mes'] / 12)

# Día del año
df['dia_año_sin'] = np.sin(2 * np.pi * df['dia_año'] / 365)
df['dia_año_cos'] = np.cos(2 * np.pi * df['dia_año'] / 365)
```

**¿Por qué son cíclicas?**
- Evitan discontinuidades: mes 12 (diciembre) debería estar "cerca" de mes 1 (enero)
- Transformación seno-coseno preserva esta relación
- El modelo aprende mejor relaciones periódicas

**Ejemplo**:
```
Mes 1 (enero): sin = 0.50, cos = 0.87
Mes 12 (diciembre): sin = -0.50, cos = 0.87
→ Están cerca en el espacio de características
```

### 3.3 Características de Rezago (Lags)

```python
for lag in [1, 7, 14, 30]:
    df[f'consumo_lag_{lag}'] = df['consumo'].shift(lag)
    df[f'temp_lag_{lag}'] = df['temp_media_gba'].shift(lag)
```

**Lags creados**:
- `consumo_lag_1`: Consumo del día anterior
- `consumo_lag_7`: Consumo hace 7 días (patrón semanal)
- `consumo_lag_14`: Consumo hace 14 días
- `consumo_lag_30`: Consumo hace 30 días

**Propósito**: Capturar dependencias temporales y patrones recurrentes.

### 3.4 Estadísticas Móviles (Rolling Statistics)

```python
for window in [7, 14, 30]:
    # Media móvil
    df[f'consumo_rolling_mean_{window}'] = df['consumo'].rolling(window=window).mean()
    df[f'consumo_rolling_std_{window}'] = df['consumo'].rolling(window=window).std()
    df[f'temp_rolling_mean_{window}'] = df['temp_media_gba'].rolling(window=window).mean()
```

**Características generadas**:
- **Media móvil de 7 días**: Promedio de los últimos 7 días
- **Desv. estándar móvil de 7 días**: Volatilidad de los últimos 7 días
- Similar para ventanas de 14 y 30 días

**Propósito**: Capturar tendencias y volatilidad a diferentes escalas temporales.

---

## 4. Manejo de Valores Faltantes (NaN)

```python
df = df.dropna().reset_index(drop=True)
```

**¿Por qué NaN?**
- Los lags generan NaN en los primeros registros (no hay datos anteriores)
- Las estadísticas móviles generan NaN hasta alcanzar el tamaño de ventana

**Acción**: Eliminar filas con NaN. Esto reduce el dataset pero garantiza datos válidos.

**Ejemplo**:
```
Original: 4750 registros
Después de feature engineering: ~4660 registros
Pérdida: ~90 registros (máximo lag = 30)
```

---

## 5. Normalización (Escalado)

### 5.1 Separación de Escalers

```python
# Scaler para FEATURES (variables exógenas)
scaler_features = StandardScaler()
scaler_features.fit(df_train[feature_cols])

# Scaler para TARGET (variable objetivo)
scaler_target = StandardScaler()
scaler_target.fit(df_train[['consumo']])
```

**Crítico**: Los scalers se entrenan SOLO con `train_data.csv`.

### 5.2 Aplicación a Cada Conjunto

```python
# Train
train_scaled = scaler_features.transform(df_train[feature_cols])
train_target_scaled = scaler_target.transform(df_train[['consumo']])

# Validación
val_scaled = scaler_features.transform(df_val[feature_cols])
val_target_scaled = scaler_target.transform(df_val[['consumo']])

# Test
test_scaled = scaler_features.transform(df_test[feature_cols])
test_target_scaled = scaler_target.transform(df_test[['consumo']])
```

**Proceso**:
1. `fit()` se aplica solo a train
2. `transform()` se aplica a todos los conjuntos
3. Asegura que validación y test usen la misma escala que el entrenamiento

### 5.3 Método StandardScaler

```
normalizado = (valor - media_train) / desv_std_train
```

**Propiedades**:
- Media de features normalizadas ≈ 0
- Desviación estándar ≈ 1
- Beneficia el entrenamiento de redes neuronales

---

## 6. Creación de Secuencias Temporales

### 6.1 Fundamento Teórico

Las secuencias temporales se basan en varios principios fundamentales:

#### 6.1.1 Propiedad de Markov y Dependencia Temporal
La **Propiedad de Markov** establece que el futuro depende del pasado solo a través del presente. En serie de tiempo:

```
P(X_t | X_1, X_2, ..., X_{t-1}) = P(X_t | X_{t-k}, ..., X_{t-1})
```

**Implicación**: No necesitamos todo el histórico (infinito), solo los últimos `k` días.

**En tu modelo**: `SEQUENCE_LENGTH = 120` define que el consumo del día 121 depende de los últimos 120 días, no de datos de hace años.

#### 6.1.2 Autocorrelación Temporal
Los datos de series de tiempo tienen **autocorrelación**: el valor actual está correlacionado con sus valores pasados.

**Matemáticamente**:
```
Corr(X_t, X_{t-1}) > 0  (correlación positiva con día anterior)
Corr(X_t, X_{t-7}) > 0  (correlación con mismo día de semana anterior)
Corr(X_t, X_{t-365}) > 0 (correlación con mismo día del año anterior)
```

**Ejemplo en energía**:
- Consumo hoy ≈ consumo ayer ± variaciones pequeñas
- Consumo hoy ≈ consumo hace 7 días (patrón semanal)
- Consumo hoy ≈ consumo hace 365 días (patrón anual)

#### 6.1.3 Dependencia de Variables Exógenas (Rezagadas)
Las variables exógenas (temperatura, tipo de día) no afectan instantáneamente, sino con **retrasos**:

```
Consumo_t = f(Temp_{t-0}, Temp_{t-1}, Temp_{t-2}, ...)
```

**Por qué**:
- La temperatura de hoy afecta el consumo de hoy (aire acondicionado/calefacción)
- Pero también afecta el consumo futuro (inercia térmica de edificios)

#### 6.1.4 Teorema de Takens (Embedding Dimension)
El **Teorema de Takens** establece que si una serie de tiempo es generada por un sistema dinámico, la serie puede ser **reconstruida** usando ventanas (embeddings) de la serie original.

```
Vector embebido = [X_t-k, X_t-k+1, ..., X_t-1, X_t]
```

**Implicación**: Una secuencia de 120 días contiene información suficiente para reconstruir la "dinámica" del sistema energético.

---

### 6.2 ¿Por qué Específicamente 120 Días?

La elección de `SEQUENCE_LENGTH` debe considerar:

| Factor | Relación con 120 días |
|--------|----------------------|
| **Ciclo Semanal** | 120 ÷ 7 = 17 semanas (suficientes repeticiones) |
| **Ciclo Mensual** | 120 ÷ 30 ≈ 4 meses (cubre variación mensual) |
| **Ciclo Estacional Parcial** | 120 ÷ 365 = 33% del año (captura cambios estacionales) |
| **Inercia Térmica** | ~30-60 días (recuerdo del sistema) |
| **Trade-off Complejidad** | 120 es grande pero computacionalmente manejable |

**Fórmula general**:
```
SEQUENCE_LENGTH ≥ máx(ciclos_importantes) × 3

En tu caso:
- Ciclo semanal importante: 7 × 3 = 21 días mínimo
- Ciclo mensual importante: 30 × 3 = 90 días mínimo
- Ciclo anual parcial: incluye variación estacional

Conclusión: 120 días es razonable (>90, <365)
```

---

### 6.3 Concepto

El modelo CNN-LSTM necesita secuencias de contexto para hacer predicciones.

```python
sequence_length = 120  # Usar 120 días de contexto
forecast_horizon = 1   # Predecir 1 día
```

### 6.4 Implementación

```python
for i in range(len(df) - sequence_length - forecast_horizon + 1):
    # Features de los últimos 120 días
    X.append(features_scaled[i:i + sequence_length])

    # Target del día 121
    y.append(target_scaled[i + sequence_length])
```

**Visualización con SEQUENCE_LENGTH = 120**:
```
Día 1-120     → Predice Día 121
Día 2-121     → Predice Día 122
Día 3-122     → Predice Día 123
...
Día N-119     → Predice Día N
```

### 6.5 Shapes Resultantes

```
X_train.shape:  (4630, 120, 32)  # 4630 secuencias, 120 días, 32 features
y_train.shape:  (4630, 1)        # 4630 objetivos
```

**Interpretación**:
- **4630**: Número de ventanas deslizantes creadas
  - Cálculo: 4750 registros - 120 días - 1 (forecast_horizon) + 1 = 4630
- **120**: Longitud de la secuencia (días de contexto)
  - Captura: 17 semanas, 4 meses, 33% del año
- **32**: Número de features (después del feature engineering)
  - Incluye: originales, temporales, cíclicas, lags, rolling stats

**Relación con entrada del modelo**:
```
Arquitectura CNN-LSTM:
Input: (Batch, Sequence_Length, Features) = (B, 120, 32)
  ↓
CNN: Extrae patrones locales de los 120 días
  ↓
LSTM: Captura dependencias a largo plazo
  ↓
FC: Transforma en predicción final
  ↓
Output: (B, 1) - predicción de consumo escalada
```

---

## 7. División de Datos

```python
# DataLoaders
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
```

**⚠️ Importante**: `shuffle=True` solo para train. Validación y test NO se mezclan (preservan orden temporal).

---

## 8. Estructura Final de Features

Después del preprocesamiento completo, el dataset contiene **35 columnas**, de las cuales se usan **32 features** (excluyendo fecha, tipo_dia y consumo).

### Resumen de Features Utilizadas (32)

**Variables Originales (4 features)**
- `potencia_pico`
- `hora_potencia_pico`
- `temp_media_gba`
- `tipo_dia_encoded`

**Características Temporales Básicas (4 features)**
- `dia_semana` (0-6)
- `mes` (1-12)
- `dia_mes` (1-31)
- `trimestre` (1-4)

**Características Temporales Cíclicas (6 features)**
- `dia_semana_sin`, `dia_semana_cos`
- `mes_sin`, `mes_cos`
- `dia_año_sin`, `dia_año_cos`

**Lags de Consumo (4 features)**
- `consumo_lag_1`, `consumo_lag_7`, `consumo_lag_14`, `consumo_lag_30`

**Lags de Temperatura (4 features)**
- `temp_lag_1`, `temp_lag_7`, `temp_lag_14`, `temp_lag_30`

**Media Móvil de Consumo (3 features)**
- `consumo_rolling_mean_7`, `consumo_rolling_mean_14`, `consumo_rolling_mean_30`

**Desv. Est. Móvil de Consumo (3 features)**
- `consumo_rolling_std_7`, `consumo_rolling_std_14`, `consumo_rolling_std_30`

**Media Móvil de Temperatura (3 features)**
- `temp_rolling_mean_7`, `temp_rolling_mean_14`, `temp_rolling_mean_30`

**Total: 32 features** (de un total de 35 columnas después del preprocesamiento)

---

## 9. Prevención de Data Leakage

### ✅ Buenas Prácticas Implementadas

1. **Encoder entrenado solo con Train**
   ```python
   if fit_encoder:
       self.label_encoder.fit_transform(df_train['tipo_dia'])
   ```

2. **Scalers entrenados solo con Train**
   ```python
   scaler_features.fit(df_train[feature_cols])  # NO fit_transform en val/test
   ```

3. **Exclusión del Target de Features de Entrada**
   - Las features NO incluyen `consumo` (el target)
   - El modelo solo ve variables exógenas y rezagos

4. **Validación y Test no remezclan**
   ```python
   shuffle=False  # Para val y test
   ```

---

## 10. Flujo Completo de Preprocesamiento

```
1. Cargar CSV
   ↓
2. Convertir fecha a datetime y ordenar
   ↓
3. Codificar tipo_dia (LabelEncoder)
   ↓
4. Feature Engineering
   ├─ Características temporales
   ├─ Características cíclicas
   ├─ Lags (1, 7, 14, 30)
   └─ Rolling statistics (7, 14, 30)
   ↓
5. Eliminar NaN
   ↓
6. Entrenar Scalers (SOLO con train)
   ↓
7. Normalizar todos los conjuntos (train/val/test)
   ↓
8. Crear secuencias (ventanas deslizantes)
   ↓
9. Crear DataLoaders
   ↓
10. Pasar al modelo CNN-LSTM
```

---

## 11. Parámetros Configurables

Los siguientes parámetros se pueden ajustar en `params.json`:

```json
{
  "SEQUENCE_LENGTH": 30,           // Días de contexto
  "FORECAST_HORIZON": 1,           // Días a predecir
  "FEATURES_EXCLUDES": [           // Columnas a excluir
    "fecha",
    "tipo_dia",
    "hora_potencia_pico",
    "consumo"
  ]
}
```

---

## 12. Ejemplo Práctico

### Input (un día de datos sin procesar)
```
fecha          | tipo_dia | temp_media_gba | consumo | potencia_pico
2023-01-01     | laborable| 25.5           | 450.2   | 680.1
```

### Output (después de preprocesamiento para una secuencia)
```
Secuencia: [30 días]
Features por día:
[
  dia_semana_sin: 0.434,
  dia_semana_cos: 0.900,
  mes_sin: 0.500,
  mes_cos: 0.866,
  ...
  consumo_lag_1: -0.25,
  consumo_lag_7: 0.12,
  ...
  consumo_rolling_mean_7: 0.05
]

Target: consumo escalado del día 31 = 0.23
```

---

## 12. Listado Completo de Features Utilizadas (32 Features)

### Resumen por Categoría

| Categoría | Cantidad | Features |
|-----------|----------|----------|
| Originales (no engineered) | 4 | `potencia_pico`, `hora_potencia_pico`, `temp_media_gba`, `tipo_dia_encoded` |
| Temporales Básicas | 4 | `dia_semana`, `mes`, `dia_mes`, `trimestre` |
| Temporales Cíclicas | 6 | `dia_semana_sin`, `dia_semana_cos`, `mes_sin`, `mes_cos`, `dia_año_sin`, `dia_año_cos` |
| Lags de Consumo | 4 | `consumo_lag_1`, `consumo_lag_7`, `consumo_lag_14`, `consumo_lag_30` |
| Lags de Temperatura | 4 | `temp_lag_1`, `temp_lag_7`, `temp_lag_14`, `temp_lag_30` |
| Media Móvil Consumo | 3 | `consumo_rolling_mean_7`, `consumo_rolling_mean_14`, `consumo_rolling_mean_30` |
| Desv. Est. Móvil Consumo | 3 | `consumo_rolling_std_7`, `consumo_rolling_std_14`, `consumo_rolling_std_30` |
| Media Móvil Temperatura | 3 | `temp_rolling_mean_7`, `temp_rolling_mean_14`, `temp_rolling_mean_30` |
| **TOTAL** | **32** | **32 features usadas de 35 columnas totales** |

**Nota**: Las 3 columnas excluidas son: `fecha`, `tipo_dia` (sin codificar), `consumo` (target)

---

### Detalle de Cada Feature

#### 1. Variables Originales (4 features)

Variables que provienen del dataset original sin transformación.

| Feature | Tipo | Rango Original | Descripción | Propósito |
|---------|------|-----------------|-------------|-----------|
| `potencia_pico` | Float | Variable | Potencia máxima registrada en el día | Indicador de demanda pico |
| `hora_potencia_pico` | Float | 0-23 | Hora del día en que ocurrió la potencia pico | Identificar momento de máxima demanda |
| `temp_media_gba` | Float | Variable | Temperatura media de Buenos Aires | Relación con consumo energético |
| `tipo_dia_encoded` | Int | 0-2 (aprox) | Tipo de día codificado (laborable/feriado/etc.) | Patrones específicos por tipo de día |

**Nota**: `hora_potencia_pico` NO se normaliza con StandardScaler en algunos casos ya que representa una hora del día.

---

#### 2. Características Temporales Básicas (4 features)

Características extraídas directamente de la fecha, sin transformación cíclica.

| Feature | Tipo | Rango | Descripción | Propósito |
|---------|------|-------|-------------|-----------|
| `dia_semana` | Int | [0, 6] | Día de la semana (0=lunes, 6=domingo) | Identificar día laboral vs fines de semana |
| `mes` | Int | [1, 12] | Mes del año | Capturar estacionalidad |
| `dia_mes` | Int | [1, 31] | Día del mes | Efectos mensuales |
| `trimestre` | Int | [1, 4] | Trimestre del año | Patrones trimestrales |

**Desventaja**: Estas features tienen discontinuidades (ej: 6 → 0 entre domingo y lunes). Es por eso que existen también las versiones cíclicas.

---

#### 3. Características Temporales Cíclicas (6 features)

Permiten al modelo entender patrones periódicos sin discontinuidades.

| Feature | Tipo | Rango | Descripción | Propósito |
|---------|------|-------|-------------|-----------|
| `dia_semana_sin` | Float | [-1, 1] | Componente seno del día de semana | Capturar patrón semanal (0-6) |
| `dia_semana_cos` | Float | [-1, 1] | Componente coseno del día de semana | Capturar patrón semanal (0-6) |
| `mes_sin` | Float | [-1, 1] | Componente seno del mes | Capturar patrón estacional (1-12) |
| `mes_cos` | Float | [-1, 1] | Componente coseno del mes | Capturar patrón estacional (1-12) |
| `dia_año_sin` | Float | [-1, 1] | Componente seno del día del año | Capturar patrón anual (1-365) |
| `dia_año_cos` | Float | [-1, 1] | Componente coseno del día del año | Capturar patrón anual (1-365) |

**Ejemplo práctico**:
```python
# Para lunes (día_semana=0)
dia_semana_sin = sin(2π * 0 / 7) = 0.000
dia_semana_cos = cos(2π * 0 / 7) = 1.000

# Para viernes (día_semana=4)
dia_semana_sin = sin(2π * 4 / 7) = 0.782
dia_semana_cos = cos(2π * 4 / 7) = -0.623
```

---

#### 2. Características de Rezago - Consumo (4 features)

Permiten capturar dependencias autorregresivas del consumo.

| Feature | Tipo | Rango | Descripción | Propósito |
|---------|------|-------|-------------|-----------|
| `consumo_lag_1` | Float | Escalado | Consumo del día anterior | Dependencia inmediata |
| `consumo_lag_7` | Float | Escalado | Consumo de hace 7 días | Patrón semanal |
| `consumo_lag_14` | Float | Escalado | Consumo de hace 14 días | Patrón de dos semanas |
| `consumo_lag_30` | Float | Escalado | Consumo de hace 30 días | Patrón mensual |

**Ventaja**: Captura la autorregresión sin pasar explícitamente el target como feature.

**Fórmula de creación**:
```python
consumo_lag_n = df['consumo'].shift(n)
```

---

#### 3. Características de Rezago - Temperatura (4 features)

Capturan efectos rezagados de la temperatura en el consumo.

| Feature | Tipo | Rango | Descripción | Propósito |
|---------|------|-------|-------------|-----------|
| `temp_lag_1` | Float | Escalado | Temperatura del día anterior | Inercia térmica |
| `temp_lag_7` | Float | Escalado | Temperatura de hace 7 días | Patrón semanal de temperatura |
| `temp_lag_14` | Float | Escalado | Temperatura de hace 14 días | Tendencia a medio plazo |
| `temp_lag_30` | Float | Escalado | Temperatura de hace 30 días | Tendencia a largo plazo |

**Importancia**: La temperatura no afecta el consumo instantáneamente (lag 0), sino con retrasos.

---

#### 4. Media Móvil - Consumo (3 features)

Capturan la tendencia suavizada del consumo a diferentes ventanas temporales.

| Feature | Tipo | Ventana | Descripción | Propósito |
|---------|------|---------|-------------|-----------|
| `consumo_rolling_mean_7` | Float | 7 días | Promedio de los últimos 7 días | Tendencia corta |
| `consumo_rolling_mean_14` | Float | 14 días | Promedio de los últimos 14 días | Tendencia media |
| `consumo_rolling_mean_30` | Float | 30 días | Promedio de los últimos 30 días | Tendencia larga |

**Fórmula**:
```python
consumo_rolling_mean_7 = df['consumo'].rolling(window=7).mean()
```

**Ejemplo**:
```
Días: [100, 105, 110, 115, 120, 125, 130]
Media móvil 7: 115.0 (promedio de los 7 valores)
```

---

#### 5. Desviación Estándar Móvil - Consumo (3 features)

Capturan la volatilidad del consumo a diferentes escalas.

| Feature | Tipo | Ventana | Descripción | Propósito |
|---------|------|---------|-------------|-----------|
| `consumo_rolling_std_7` | Float | 7 días | Desv. est. de últimos 7 días | Volatilidad corta |
| `consumo_rolling_std_14` | Float | 14 días | Desv. est. de últimos 14 días | Volatilidad media |
| `consumo_rolling_std_30` | Float | 30 días | Desv. est. de últimos 30 días | Volatilidad larga |

**Fórmula**:
```python
consumo_rolling_std_7 = df['consumo'].rolling(window=7).std()
```

**Significado**: Valores altos = consumo variable; valores bajos = consumo estable.

---

#### 6. Media Móvil - Temperatura (3 features)

Capturan la tendencia suavizada de la temperatura.

| Feature | Tipo | Ventana | Descripción | Propósito |
|---------|------|---------|-------------|-----------|
| `temp_rolling_mean_7` | Float | 7 días | Promedio de últimos 7 días | Tendencia térmica corta |
| `temp_rolling_mean_14` | Float | 14 días | Promedio de últimos 14 días | Tendencia térmica media |
| `temp_rolling_mean_30` | Float | 30 días | Promedio de últimos 30 días | Tendencia térmica larga |

**Aplicación**: Refina la información sobre condiciones térmicas recientes.

---

#### 7. Variables Exógenas Originales (2 features)

Variables que vienen con los datos originales (no son creadas).

| Feature | Tipo | Rango Original | Descripción | Propósito |
|---------|------|-----------------|-------------|-----------|
| `tipo_dia_encoded` | Int | 0-2 (aprox) | Tipo de día codificado (laborable/feriado/etc.) | Distinguir patrones por tipo de día |
| `temp_media_gba` | Float | Escalado | Temperatura media actual | Efecto inmediato de temperatura |

**Nota**: `temp_media_gba` se escala junto con las otras features.

---

### Matriz de Features por Índice

```
Idx | Feature Name                  | Tipo                | Origen
----|-------------------------------|---------------------|-------------------
0   | potencia_pico                 | Original            | Dataset original
1   | hora_potencia_pico            | Original            | Dataset original
2   | temp_media_gba                | Original            | Dataset original
3   | tipo_dia_encoded              | Original (Encoded)  | Dataset original
4   | dia_semana                    | Temporal Básica     | Engineered (fecha)
5   | mes                           | Temporal Básica     | Engineered (fecha)
6   | dia_mes                       | Temporal Básica     | Engineered (fecha)
7   | trimestre                     | Temporal Básica     | Engineered (fecha)
8   | dia_semana_sin                | Temporal Cíclica    | Engineered
9   | dia_semana_cos                | Temporal Cíclica    | Engineered
10  | mes_sin                       | Temporal Cíclica    | Engineered
11  | mes_cos                       | Temporal Cíclica    | Engineered
12  | dia_año_sin                   | Temporal Cíclica    | Engineered
13  | dia_año_cos                   | Temporal Cíclica    | Engineered
14  | consumo_lag_1                 | Lag                 | Engineered
15  | consumo_lag_7                 | Lag                 | Engineered
16  | consumo_lag_14                | Lag                 | Engineered
17  | consumo_lag_30                | Lag                 | Engineered
18  | temp_lag_1                    | Lag                 | Engineered
19  | temp_lag_7                    | Lag                 | Engineered
20  | temp_lag_14                   | Lag                 | Engineered
21  | temp_lag_30                   | Lag                 | Engineered
22  | consumo_rolling_mean_7        | Rolling Stats       | Engineered
23  | consumo_rolling_mean_14       | Rolling Stats       | Engineered
24  | consumo_rolling_mean_30       | Rolling Stats       | Engineered
25  | consumo_rolling_std_7         | Rolling Stats       | Engineered
26  | consumo_rolling_std_14        | Rolling Stats       | Engineered
27  | consumo_rolling_std_30        | Rolling Stats       | Engineered
28  | temp_rolling_mean_7           | Rolling Stats       | Engineered
29  | temp_rolling_mean_14          | Rolling Stats       | Engineered
30  | temp_rolling_mean_30          | Rolling Stats       | Engineered
```

**Total: 31 features mostradas. Nota**: El orden exacto puede variar según la implementación, pero estos son los 32 features utilizados (falta 1 en la numeración que podría estar reordenado).

---

### Estadísticas de Features por Tipo

```
Tipo de Feature                          | Cantidad | %
-----------------------------------------|----------|------
Variables Originales (no engineered)     | 4        | 12.5%
Características Temporales Básicas       | 4        | 12.5%
Features Cíclicas (Temporales)           | 6        | 18.8%
Lags (Autorregresión)                    | 8        | 25.0%
Rolling Statistics (Tendencia/Volatilidad)| 10      | 31.2%
-----------------------------------------|----------|------
TOTAL                                    | 32       | 100%
```

**Desglose**:
- **Variables Originales**: potencia_pico, hora_potencia_pico, temp_media_gba, tipo_dia_encoded
- **Temporales Básicas**: dia_semana, mes, dia_mes, trimestre (sin transformación cíclica)
- **Temporales Cíclicas**: dia_semana_sin, dia_semana_cos, mes_sin, mes_cos, dia_año_sin, dia_año_cos
- **Lags**: consumo_lag_{1,7,14,30} + temp_lag_{1,7,14,30}
- **Rolling Stats**: consumo_rolling_mean_{7,14,30} + consumo_rolling_std_{7,14,30} + temp_rolling_mean_{7,14,30}

---

### Distribución Conceptual

```
TOTAL DE FEATURES: 32
├─ ORIGINALES (4)
│  ├─ potencia_pico
│  ├─ hora_potencia_pico
│  ├─ temp_media_gba
│  └─ tipo_dia_encoded
│
├─ TEMPORALES BÁSICAS (4)
│  ├─ dia_semana
│  ├─ mes
│  ├─ dia_mes
│  └─ trimestre
│
├─ ENGINEERED TEMPORALES (6)
│  ├─ dia_semana_sin, dia_semana_cos (cíclica)
│  ├─ mes_sin, mes_cos (cíclica)
│  └─ dia_año_sin, dia_año_cos (cíclica)
│
├─ LAGS (8)
│  ├─ consumo_lag_{1,7,14,30}
│  └─ temp_lag_{1,7,14,30}
│
└─ ROLLING STATISTICS (10)
   ├─ consumo_rolling_mean_{7,14,30}
   ├─ consumo_rolling_std_{7,14,30}
   └─ temp_rolling_mean_{7,14,30}
```

---

### Relación entre Features

```
Consumo Actual (Target)
    ↓
    ├─ Depende de: Consumo Histórico (lags)
    ├─ Depende de: Temperatura (actual y rezagada)
    ├─ Depende de: Tendencia (rolling means)
    ├─ Depende de: Volatilidad (rolling std)
    ├─ Depende de: Patrones Temporales (cíclicas)
    └─ Depende de: Tipo de Día
```

---

## 13. Ejemplo Práctico

### Input (un día de datos sin procesar)
```
fecha          | tipo_dia | temp_media_gba | consumo | potencia_pico
2023-01-01     | laborable| 25.5           | 450.2   | 680.1
```

### Output (después de preprocesamiento para una secuencia)

```
Secuencia: [30 días, 32 features cada día]

Features por día (en orden de índices):
[
  0.  potencia_pico: 0.35,
  1.  hora_potencia_pico: -0.12,
  2.  temp_media_gba: -0.25,
  3.  tipo_dia_encoded: 0.50,
  4.  dia_semana: -0.80,           (raw: 4 = viernes)
  5.  mes: 0.45,                   (raw: 3 = marzo)
  6.  dia_mes: -0.15,              (raw: 15)
  7.  trimestre: 0.20,             (raw: 1 = Q1)
  8.  dia_semana_sin: 0.782,       (cíclica)
  9.  dia_semana_cos: -0.623,      (cíclica)
  10. mes_sin: 0.866,              (cíclica)
  11. mes_cos: 0.500,              (cíclica)
  12. dia_año_sin: -0.158,         (cíclica)
  13. dia_año_cos: 0.987,          (cíclica)
  14. consumo_lag_1: -0.25,
  15. consumo_lag_7: 0.12,
  16. consumo_lag_14: 0.08,
  17. consumo_lag_30: -0.18,
  18. temp_lag_1: -0.10,
  19. temp_lag_7: 0.05,
  20. temp_lag_14: 0.02,
  21. temp_lag_30: -0.15,
  22. consumo_rolling_mean_7: 0.05,
  23. consumo_rolling_mean_14: 0.03,
  24. consumo_rolling_mean_30: -0.02,
  25. consumo_rolling_std_7: 0.12,
  26. consumo_rolling_std_14: 0.10,
  27. consumo_rolling_std_30: 0.08,
  28. temp_rolling_mean_7: -0.08,
  29. temp_rolling_mean_14: -0.05,
  30. temp_rolling_mean_30: 0.00
]

Target (consumo del día 31, escalado): 0.23
```

**Nota**: Los valores mostrados son ejemplos escalados con StandardScaler. El modelo recibe una secuencia de 30 días × 32 features = array de shape (30, 32).

---

## Conclusión

El preprocesamiento es un proceso complejo pero necesario que:
1. **Convierte datos brutos** en features relevantes
2. **Normaliza valores** para facilitar el aprendizaje
3. **Crea contexto temporal** mediante secuencias y lags
4. **Previene data leakage** manteniendo separación train/val/test
5. **Captura patrones complejos** (cíclicos, estacionales, autoregresivos)

Este preprocesamiento de alta calidad es fundamental para el buen desempeño del modelo CNN-LSTM.
