# Parámetros en Arquitectura CNN-LSTM

## ¿Qué Son los Parámetros?

En redes neuronales, los **parámetros** son los valores numéricos que la red aprende durante el entrenamiento para hacer predicciones. No deben confundirse con **hiperparámetros** (que se fijan antes del entrenamiento).

### Definición Precisa

```
Parámetro = Peso (Weight) + Sesgo (Bias)
```

**Ejemplo simple - Neurona individual:**
```
y = w₁×x₁ + w₂×x₂ + ... + wₙ×xₙ + b

Parámetros:
- w₁, w₂, ..., wₙ = Pesos (weights)
- b = Sesgo (bias)
```

---

## Estructura de Parámetros en tu Modelo CNN-LSTM

Tu arquitectura tiene parámetros en 6 tipos de capas:

### 1. Capas Convolucionales (Conv1d)

```python
self.conv1 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
```

**Parámetros = Pesos + Sesgos**

```
Número de parámetros en conv1:
= (kernel_size × in_channels × out_channels) + out_channels
= (3 × 32 × 64) + 64
= 6,144 + 64
= 6,208 parámetros
```

**¿Qué aprendes aquí?**
- Los 6,144 pesos del kernel (filtro convolucional)
- Los 64 sesgos (uno por cada canal de salida)

**Visualización:**
```
Input: (Batch, Sequence=120, Channels=32)
  ↓ [Conv1d]
  ├─ Kernel: 3×32 matriz (se aplica a cada posición temporal)
  ├─ Sesgos: 64 valores
  └─ Output: (Batch, Sequence=120, Channels=64)
```

---

### 2. Capas Batch Normalization (BatchNorm1d)

```python
self.bn1 = nn.BatchNorm1d(64)
```

**Parámetros:**
```
Número de parámetros = (num_features × 2) + 2
= (64 × 2) + 2
= 128 + 2
= 130 parámetros
```

**¿Qué aprendes aquí?**
- **Gamma (γ)**: 64 pesos de escalado
- **Beta (β)**: 64 sesgos de desplazamiento
- **Media corrida**: 64 valores (no se consideran "aprendibles" tradicionalmente)
- **Varianza corrida**: 64 valores (idem)

**Fórmula de BatchNorm:**
```
y = γ × (x - media) / √(varianza + ε) + β
```

---

### 3. Capas LSTM

```python
self.lstm1 = nn.LSTM(input_size=128, hidden_size=64, num_layers=1)
```

**Parámetros por compuerta (LSTM tiene 4 compuertas):**

```
Cada LSTM tiene 4 compuertas:
1. Input gate (i_t)
2. Forget gate (f_t)
3. Cell gate (g_t)
4. Output gate (o_t)

Parámetros por compuerta = (input_size + hidden_size) × hidden_size + hidden_size

Total para 1 capa LSTM:
= 4 × [(input_size + hidden_size) × hidden_size + hidden_size]
= 4 × [(128 + 64) × 64 + 64]
= 4 × [192 × 64 + 64]
= 4 × [12,288 + 64]
= 4 × 12,352
= 49,408 parámetros
```

**¿Qué aprendes aquí?**
- 4 conjuntos de pesos para las 4 compuertas
- Cada compuerta aprende a decidir qué información pasar/olvidar
- Los sesgos de cada compuerta

**Fórmula LSTM (simplificada):**
```
i_t = σ(W_ii × x_t + W_hi × h_{t-1} + b_i)  [Input gate]
f_t = σ(W_if × x_t + W_hf × h_{t-1} + b_f)  [Forget gate]
g_t = tanh(W_ig × x_t + W_hg × h_{t-1} + b_g) [Cell gate]
o_t = σ(W_io × x_t + W_ho × h_{t-1} + b_o)  [Output gate]

c_t = f_t ⊙ c_{t-1} + i_t ⊙ g_t             [Cell state]
h_t = o_t ⊙ tanh(c_t)                        [Hidden state]

Donde σ = sigmoid, tanh = activation, ⊙ = elemento a elemento
```

---

### 4. Capas Fully Connected (Linear/Dense)

```python
self.fc1 = nn.Linear(in_features=32, out_features=64)
```

**Parámetros:**
```
= (in_features × out_features) + out_features
= (32 × 64) + 64
= 2,048 + 64
= 2,112 parámetros
```

**¿Qué aprendes aquí?**
- 2,048 pesos (matriz de transformación)
- 64 sesgos (desplazamiento)

**Fórmula:**
```
y = W × x + b

Donde:
W = matriz de pesos (32 × 64)
b = vector de sesgos (64)
```

---

## Distribución Total de Parámetros en tu Modelo

Basándome en tu arquitectura CNN-LSTM:

```python
class CNNLSTMModel(nn.Module):
    def __init__(self, input_channels=32, forecast_horizon=1):
        # Bloque CNN 1
        self.conv1 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3)
        self.bn1 = nn.BatchNorm1d(64)
        self.conv2 = nn.Conv1d(in_channels=64, out_channels=64, kernel_size=3)
        self.bn2 = nn.BatchNorm1d(64)
        self.pool1 = nn.MaxPool1d(kernel_size=2)

        # Bloque CNN 2
        self.conv3 = nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3)
        self.bn3 = nn.BatchNorm1d(128)
        self.conv4 = nn.Conv1d(in_channels=128, out_channels=128, kernel_size=3)
        self.bn4 = nn.BatchNorm1d(128)
        self.pool2 = nn.MaxPool1d(kernel_size=2)

        # LSTM
        self.lstm1 = nn.LSTM(input_size=128, hidden_size=64, num_layers=1)
        self.lstm2 = nn.LSTM(input_size=64, hidden_size=32, num_layers=1)

        # Fully Connected
        self.fc1 = nn.Linear(32, 64)
        self.bn5 = nn.BatchNorm1d(64)
        self.fc2 = nn.Linear(64, 32)
        self.bn6 = nn.BatchNorm1d(32)
        self.fc3 = nn.Linear(32, forecast_horizon)
```

### Cálculo de Parámetros por Capa

| Capa | Tipo | Entrada | Salida | Parámetros | % |
|------|------|---------|--------|-----------|---|
| conv1 | Conv1d | 32 | 64 | 6,208 | 0.3% |
| bn1 | BatchNorm | 64 | 64 | 130 | 0.0% |
| conv2 | Conv1d | 64 | 64 | 12,416 | 0.6% |
| bn2 | BatchNorm | 64 | 64 | 130 | 0.0% |
| conv3 | Conv1d | 64 | 128 | 24,832 | 1.2% |
| bn3 | BatchNorm | 128 | 128 | 256 | 0.0% |
| conv4 | Conv1d | 128 | 128 | 49,664 | 2.4% |
| bn4 | BatchNorm | 128 | 128 | 256 | 0.0% |
| lstm1 | LSTM | 128 | 64 | 49,408 | 2.4% |
| lstm2 | LSTM | 64 | 32 | 9,216 | 0.4% |
| fc1 | Linear | 32 | 64 | 2,112 | 0.1% |
| bn5 | BatchNorm | 64 | 64 | 130 | 0.0% |
| fc2 | Linear | 64 | 32 | 2,080 | 0.1% |
| bn6 | BatchNorm | 32 | 32 | 64 | 0.0% |
| fc3 | Linear | 32 | 1 | 33 | 0.0% |
| **TOTAL** | | | | **~157,000** | **100%** |

---

## Gráfico de Distribución de Parámetros

### Por Tipo de Capa

```
Distribución de 157,000 parámetros:

LSTM:             58,624  (37%)  ████████████████████████████████
Capas Conv1d:     93,120  (59%)  ██████████████████████████████████████████████████
Linear:           4,225   (3%)   ██
BatchNorm:        966     (1%)   █

Total:            157,000 (100%)
```

### Interpretación

**¿Por qué LSTM tiene tantos parámetros?**
- Las 4 compuertas del LSTM (input, forget, cell, output)
- Cada compuerta aprende transformaciones complejas
- Más parámetros = mayor capacidad de aprender dependencias temporales

**¿Por qué CNN tiene menos que LSTM?**
- Conv1d usa kernels pequeños (3×3)
- Comparten pesos (parámetros reutilizados)
- Más eficiente que capas densas

**¿Por qué Fully Connected es poco?**
- Solo 3 capas lineales
- Transforman 32 → 1 (compresión final)
- No necesita muchos parámetros

---

## Parámetros vs Hiperparámetros

### Parámetros (Aprendibles durante entrenamiento)
```
- Pesos (W) en cada capa
- Sesgos (b) en cada capa
- Gamma (γ) y Beta (β) en BatchNorm
- Se actualizan con backpropagation
```

### Hiperparámetros (Se fijan antes del entrenamiento)
```
- SEQUENCE_LENGTH = 120
- BATCH_SIZE = 32
- LEARNING_RATE = 0.001
- NUM_EPOCHS = 100
- Arquitectura de capas (Conv1d, LSTM, etc.)
```

---

## Impacto de Parámetros en Entrenamiento

### Ventajas: Más Parámetros

```
✓ Mayor capacidad de aprendizaje
✓ Puede capturar patrones complejos
✓ Mejor ajuste a datos de entrenamiento
```

### Desventajas: Más Parámetros

```
✗ Mayor riesgo de overfitting
✗ Más tiempo de entrenamiento
✗ Más memoria requerida
✗ Más datos necesarios para evitar overfitting
```

### Regla Práctica

```
Datos disponibles ≥ 10 × Número de parámetros

En tu caso:
- Parámetros: 157,000
- Necesitas: 157,000 × 10 = 1,570,000 muestras mínimo
- Tienes: 4,630 secuencias
- NOTA: Estás por debajo del ideal, mitigar con regularización
```

---

## Cómo se Actualizan los Parámetros

### Proceso de Entrenamiento

```
1. Forward Pass (Predicción)
   Input → Conv → LSTM → FC → Output

2. Calcular Pérdida (Loss)
   loss = MSE(predicción, real)

3. Backward Pass (Retropropagación)
   Calcula gradientes de la pérdida respecto a cada parámetro
   ∂Loss/∂W, ∂Loss/∂b, etc.

4. Actualizar Parámetros (Optimizer)
   W_nuevo = W_viejo - learning_rate × ∂Loss/∂W
   b_nuevo = b_viejo - learning_rate × ∂Loss/∂b
```

### En tu Código PyTorch

```python
# Define optimizer (actualiza parámetros)
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Loop de entrenamiento
for epoch in range(epochs):
    for batch_X, batch_y in train_loader:
        # 1. Forward
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)

        # 2. Backward (calcula gradientes)
        optimizer.zero_grad()  # Limpia gradientes anteriores
        loss.backward()        # Retropropaga

        # 3. Actualizar (modifica parámetros)
        optimizer.step()       # Actualiza W y b según gradientes
```

---

## Visualización de Parámetros en una Capa Conv1d

### ¿Qué es el Kernel Size?

El **kernel size** (tamaño del filtro) define cuántos elementos consecutivos se procesan a la vez en cada paso de la convolución.

```
kernel_size = 1  → Procesa 1 elemento a la vez
kernel_size = 3  → Procesa 3 elementos consecutivos
kernel_size = 5  → Procesa 5 elementos consecutivos
kernel_size = 7  → Procesa 7 elementos consecutivos
```

### Ejemplo Visual: Conv1d con Kernel Size = 3

```
Secuencia de entrada (120 días con 32 features cada uno):

Día:      [1]  [2]  [3]  [4]  [5]  [6]  [7]  ...  [120]
Value:    [x₁] [x₂] [x₃] [x₄] [x₅] [x₆] [x₇] ...  [x₁₂₀]

Kernel de tamaño 3:
┌─────────────┐
│ [x₁] [x₂] [x₃] │  ← Primera ventana
└─────────────┘
       ┌─────────────┐
       │ [x₂] [x₃] [x₄] │  ← Segunda ventana (desplazado en 1)
       └─────────────┘
              ┌─────────────┐
              │ [x₃] [x₄] [x₅] │  ← Tercera ventana
              └─────────────┘
                     ... continúa hasta el final
```

### Comparación de Kernel Sizes

| Kernel | Rango Temporal | Parámetros | Caso de Uso |
|--------|----------------|-----------|------------|
| **1** | Solo el día actual | Menos | Cambios instantáneos |
| **3** | 3 días (2 pasados + actual) | Moderado | Patrones cortos (3 días) |
| **5** | 5 días | Más | Patrones semanales parciales |
| **7** | 7 días (semana completa) | Mucho más | Ciclos semanales completos |

### En tu Modelo

```python
self.conv1 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
```

**Con kernel_size = 3:**
- Cada filtro ve 3 días consecutivos a la vez
- Puede detectar transiciones entre días
- Más eficiente que kernel_size=5 o 7

**Cálculo de parámetros:**
```
Parámetros = kernel_size × in_channels × out_channels + out_channels
           = 3 × 32 × 64 + 64
           = 6,144 + 64
           = 6,208 parámetros
```

### Ejemplo Práctico: Qué Aprenden los Kernels

Con **kernel_size = 3** y **out_channels = 64**, el modelo aprende **64 detectores especializados** (filtros).

Cada filtro puede aprender patrones como:

```
Filtro 1: "Detectar picos ascendentes de 3 días"
─────────────────────────────────────────────
Patrón aprendido: [bajo, medio, alto]
Ejemplo: Días con temp [20°C, 25°C, 30°C]
Activa cuando: temperatura subiendo

Filtro 2: "Detectar caídas de consumo"
──────────────────────────────────────
Patrón aprendido: [alto, medio, bajo]
Ejemplo: Consumo [500 GWh, 400 GWh, 300 GWh]
Activa cuando: consumo bajando

Filtro 3: "Detectar estabilidad"
────────────────────────────────
Patrón aprendido: [valor, valor, valor]
Ejemplo: Temp [25°C, 25°C, 25°C]
Activa cuando: condiciones estables

Filtro 4: "Detectar variabilidad alta"
──────────────────────────────────────
Patrón aprendido: [valor_1, valor_2, valor_3] (muy diferentes)
Activa cuando: consumo o temperatura cambia mucho

... 60 filtros más ...

Filtro 64: "Detectar patrón semanal"
─────────────────────────────────────
Patrón aprendido: [patrón específico de 3 días]
Activa cuando: detecta ciclo semanal
```

### ¿Son como "direcciones"?

Tu intuición tiene **parte de razón**, pero no exactamente. Déjame explicar:

#### En Procesamiento de Imágenes (donde surgieron las CNNs)

```
Kernels detectan DIRECCIONES/ORIENTACIONES:
┌─────────────────────────┐
│ Kernel horizontal →     │  Detecta bordes horizontales
│ Kernel vertical ↓       │  Detecta bordes verticales
│ Kernel diagonal ↙       │  Detecta bordes diagonales
└─────────────────────────┘

Los bordes en 0°, 90°, 45°, 135° son direcciones reales.
```

#### En Series de Tiempo Energéticas (tu caso)

```
Los "kernels" NO detectan direcciones espaciales, sino
PATRONES TEMPORALES:

┌────────────────────────────────────┐
│ Kernel 1: Detecta "ascenso"        │  Dirección: ARRIBA
│ Kernel 2: Detecta "descenso"       │  Dirección: ABAJO
│ Kernel 3: Detecta "estabilidad"    │  Dirección: HORIZONTAL
│ Kernel 4: Detecta "volatilidad"    │  Dirección: "RUIDOSO"
│ Kernel 5: Detecta "cambio brusco"  │  Dirección: "PICO/CAÍDA"
└────────────────────────────────────┘
```

Así que **SÍ**, podríamos decir que los kernels detectan algo similar a "direcciones de cambio" en series de tiempo:
- Ascendente (↑)
- Descendente (↓)
- Plano (→)
- Ruidoso (≈)
- Oscilante (∿)

---

### Analogía Más Precisa: "Detectores de Comportamiento"

```
out_channels = 64 significa:
"El modelo aprende 64 formas diferentes de comportamiento
en la serie de tiempo"

Cada canal (kernel) se especializa en:
- Un patrón temporal específico
- Una "firma energética" particular
- Un "comportamiento" característico

Juntos, estos 64 detectores capturan la diversidad
de patrones en el consumo de energía.
```

---

### Visualización: Cómo los 64 Kernels Trabajan Juntos

```
Input: [día₁, día₂, día₃] con 32 features

            ↓
   ┌────────────────────────────────┐
   │ Kernel 1: Detecta ascensos     │ → Salida: 0.95 (ALTO, patrón detectado)
   │ Kernel 2: Detecta descensos    │ → Salida: 0.15 (BAJO, no detectado)
   │ Kernel 3: Detecta estabilidad  │ → Salida: 0.30 (MEDIO)
   │ Kernel 4: Detecta volatilidad  │ → Salida: 0.70 (ALTO)
   │ Kernel 5: Detecta picos        │ → Salida: 0.88 (ALTO)
   │ ...                            │
   │ Kernel 64: Detecta patrón semanal │ → Salida: 0.45 (MEDIO)
   └────────────────────────────────┘

Output: [0.95, 0.15, 0.30, 0.70, 0.88, ..., 0.45]
        64 valores que describen qué patrones se detectaron

Esta "firma" de 64 valores es lo que LSTM procesa después.
```

---

### Ejemplo Numérico Completo

**Escenario:** Detectar si hay subida de temperatura y consumo

```
Entrada (3 días consecutivos):
Día 1: temp=20°C, consumo=450 GWh
Día 2: temp=25°C, consumo=480 GWh
Día 3: temp=30°C, consumo=510 GWh

Los 64 kernels evalúan esto:

Kernel "Ascenso Suave":
  w = [0.3, 0.5, 0.9]  (pesa más el último día)
  Salida = 0.3×20 + 0.5×25 + 0.9×30 = 6 + 12.5 + 27 = 45.5 → NORMALIZADO a 0.92

Kernel "Volatilidad Alta":
  w = [1.0, -0.8, 1.0]  (detecta cambios grandes)
  Salida = 1.0×20 - 0.8×25 + 1.0×30 = 20 - 20 + 30 = 30 → NORMALIZADO a 0.65

Kernel "Consumo Bajo":
  w = [-0.5, -0.3, -0.2]  (pesa valores bajos)
  Salida = -0.5×450 - 0.3×480 - 0.2×510 = -225 - 144 - 102 = -471 → NORMALIZADO a 0.01

... 61 kernels más ...

Resultado final: 64 valores entre 0 y 1
Estos 64 valores van a LSTM para decidir si es un patrón importante
```

---

### Resumen: ¿Kernels = Direcciones?

**Sí, aproximadamente:**
```
en_imágenes:        direcciones espaciales (0°, 45°, 90°, etc.)
en_series_tiempo:   direcciones de cambio (arriba, abajo, caído, etc.)

Mejor término: "Detectores de patrones especializados"
Cada uno se especializa en una "dirección" o "comportamiento" diferente
```

El número de kernels (**out_channels**) define cuántos detectores especializados tienes:
- **64 kernels** = 64 formas diferentes de analizar los datos
- Más kernels = mayor capacidad para detectar patrones complejos
- Menos kernels = más eficiente pero menos expresivo


### ¿Por qué kernel_size = 3 en tu modelo?

```
✓ Captura cambios de 3 días (corto plazo)
✓ Eficiente computacionalmente (no demasiados parámetros)
✓ Sirve para detectar transiciones suaves
✗ No ve patrones semanales completos (7 días)
```

### Si quisieras kernel_size = 7 (Semana completa)

```python
self.conv1 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=7, padding=1)
```

**Cambios:**
```
Parámetros = 7 × 32 × 64 + 64
           = 14,336 + 64
           = 14,400 parámetros (vs 6,208 antes)

Ventaja: Ve toda una semana a la vez
Desventaja: Más parámetros, más overfitting, más lento
```

### Visualización Completa: Conv1d en tu Arquitectura

```
Input sequence: (Batch, Sequence=120, Channels=32)
                 32 features × 120 días

Conv1d (kernel=3):
┌──────────────────────────────────────┐
│ Kernel 1: Ve [día i-1, día i, día i+1]  │
│           Aprende patrón de 3 días      │
├──────────────────────────────────────┤
│ Kernel 2: Ve [día i-1, día i, día i+1]  │
│           Aprende otro patrón           │
├──────────────────────────────────────┤
│ ... × 64 filtros totales              │
└──────────────────────────────────────┘
        ↓
Output: (Batch, Sequence=120, Channels=64)
        64 features × 120 días (con patrones aprendidos)
```

---

### Ejemplo Numérico Completo

**Input:** Consumo en 3 días consecutivos
```
Día 1: [450 GWh, temp=20°C, tipo_dia=0]
Día 2: [480 GWh, temp=22°C, tipo_dia=0]
Día 3: [510 GWh, temp=24°C, tipo_dia=0]
```

**Kernel aprendido (ejemplo):**
```
w₁ = 0.5  (peso para día 1)
w₂ = 0.7  (peso para día 2)
w₃ = 0.9  (peso para día 3)
b = 0.1   (sesgo)

Salida del filtro:
= 0.5×450 + 0.7×480 + 0.9×510 + 0.1
= 225 + 336 + 459 + 0.1
= 1,020.1
```

Esto se repite para los 120 días y los 64 filtros.

---

## Ejemplo: Conv1d con Diferentes Kernel Sizes

```
Entrada: Secuencia de 120 días

kernel_size=1:     kernel_size=3:      kernel_size=5:
┌─┐                ┌───┐              ┌─────┐
│1│ × 120          │1-3│ × 118        │1-5│  × 116
├─┤                ├───┤              ├─────┤
│2│                │2-4│              │2-6│
├─┤                ├───┤              ├─────┤
│3│                │3-5│              │3-7│
├─┤                ├───┤              ├─────┤
...                ...                ...

Ventanas: 120      Ventanas: 118      Ventanas: 116
(sin padding)      (con padding=1)    (con padding=2)
```

Con `padding=1` se añaden 1 columna de ceros a cada lado para mantener 120 ventanas.

---

## Ejemplo: Conv1d con Parámetros en tu Modelo

### Ejemplo: Conv1d con Parámetros en tu Modelo

Tu primera convolución:
```python
self.conv1 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
```

**Significado:**
- **in_channels=32**: Cada día tiene 32 features
- **out_channels=64**: Genera 64 patrones nuevos
- **kernel_size=3**: Ve 3 días a la vez
- **padding=1**: Rellena con ceros para mantener longitud

**Operación:**
```
Para cada ventana de 3 días:
  [día₁, día₂, día₃]  (cada día con 32 features)
        ↓ (64 filtros diferentes)
  [patrón₁, patrón₂, ..., patrón₆₄]

Se repite para todos los 120 días
```

**Resultado:**
```
Input:  (Batch, 120, 32)   # 120 días, 32 features cada uno
Output: (Batch, 120, 64)   # 120 días, 64 patrones aprendidos
```

---

## Conclusión

Los **parámetros** en arquitectura CNN-LSTM son:

1. **Pesos (W)**: Transformaciones que aprende el modelo
2. **Sesgos (b)**: Desplazamientos que ajustan predicciones
3. **Totales**: ~157,000 en tu modelo
4. **Función**: Capturar patrones complejos en series de tiempo
5. **Aprendizaje**: Se actualizan iterativamente con backpropagation

La distribución de parámetros (LSTM > Conv > Linear) refleja que tu modelo **prioriza aprender dependencias temporales largas** sobre detección de patrones locales.
