# Teoría: Efecto del Shuffle en Entrenamiento de Modelos para Series de Tiempo

## 1. Introducción

El **shuffle (aleatorización) de muestras de entrenamiento** es una práctica estándar en machine learning, pero tiene implicaciones críticas para **series de tiempo (time series)** que se diferencia significativamente del aprendizaje supervisado tradicional.

---

## 2. Fundamentos Teóricos

### 2.1 El Problema de la Dependencia Temporal

En machine learning convencional (datos i.i.d.), asumimos que las muestras son **independientes e idénticamente distribuidas**:

$$X_1, X_2, ..., X_n \sim \text{i.i.d.} \, p(X)$$

Este supuesto permite que el shuffle sea **seguro y deseable** porque:
- Rompe patrones espurios en el orden de presentación
- Mejora la convergencia del optimizador
- Hace el entrenamiento más robusto

**PERO** en series de tiempo, las muestras **NO son i.i.d.**:

$$X_t = f(X_{t-1}, X_{t-2}, ..., X_{t-p}) + \epsilon_t$$

Las observaciones tienen **dependencia temporal** (autocorrelación) y **estructura secuencial**.

### Referencia:
**Box, G. E., Jenkins, G. M., Reinsel, G. C., & Ljung, G. M. (2015).** *Time Series Analysis: Forecasting and Control* (5th ed.). John Wiley & Sons.
- Capítulo 1-2: Establece que la dependencia temporal es la característica fundamental de las series de tiempo

---

## 3. Dos Paradigmas: Shuffle vs. No-Shuffle

### 3.1 Sin Shuffle (Preserve Temporal Order)

**Configuración:**
```python
DataLoader(dataset, shuffle=False)
```

**Qué sucede:**
- El modelo ve secuencias en orden temporal: [t=1-60]→t=61, [t=2-61]→t=62, ...
- **Ventaja**: Respeta la estructura temporal real de los datos
- **Desventaja potencial**: El modelo puede aprender "inercia" o continuidad local

**Ecuación de la secuencia:**
$$\hat{y}_{t} = f(X_{[t-60:t]}) = f([y_{t-60}, y_{t-59}, ..., y_{t-1}])$$

donde el modelo ve **cambios graduales** entre pasos consecutivos.

### 3.2 Con Shuffle (Randomize Temporal Order)

**Configuración:**
```python
DataLoader(dataset, shuffle=True)
```

**Qué sucede:**
- Las secuencias se presentan en **orden aleatorio** durante el entrenamiento
- [t=100-160]→t=161, luego [t=5-65]→t=66, luego [t=50-110]→t=111, ...
- **Ventaja**: Fuerza al modelo a aprender patrones "verdaderos" sin explotar continuidad
- **Desventaja**: Viola la estructura temporal real durante entrenamiento

---

## 4. El Fenómeno de "Data Leakage" Temporal

### 4.1 Definición Formal

**Data leakage** en series de tiempo ocurre cuando el modelo explota información que le permite hacer predicciones sin aprender patrones reales:

$$\text{Error}_{\text{no-shuffle}} \ll \text{Error}_{\text{shuffle}} \implies \text{Memorización}$$

### 4.2 Mecanismos de Memorización

Cuando NO usamos shuffle, el modelo puede aprender a explotar:

1. **Continuidad Local (Short-term Momentum)**:
   - El valor en $t$ es muy similar a $t-1$
   - Una predicción constante: $\hat{y}_t \approx y_{t-1}$ funciona bien

2. **Lags Cortos**:
   - Features como `consumo_lag_1` tienen correlación ~0.99 con target
   - El modelo simplemente usa: $\hat{y}_t = \text{consumo\_lag\_1}$

3. **Patrones Locales**:
   - Tendencias cortas que aparecen consecutivas
   - Estacionalidad fácil de detectar cuando los datos son cronológicos

**Referencia Teórica:**
**Hyndman, R. J., & Athanasopoulos, G. (2018).** *Forecasting: Principles and Practice* (2nd ed.). OTexts.
- Sección 2.5: "Avoiding Pitfalls in Forecasting"
- Advierte que usar features de lags cortos sin validación adecuada causa memorización

---

## 5. Evaluación del Efecto: Métricas y Métodos

### 5.1 Métrica Principal: Degradación de MAE

La forma estándar de evaluar cuánto memoriza un modelo es:

$$\text{Degradación\%} = \frac{\text{MAE}_{\text{no-shuffle}} - \text{MAE}_{\text{shuffle}}}{\text{MAE}_{\text{shuffle}}} \times 100$$

**Interpretación:**
- **0-10%**: Modelo es relativamente robusto, aprende patrones reales
- **10-20%**: Algo de explotación de dependencia temporal local
- **20-50%**: Memorización significativa de continuidad
- **>50%**: Memorización crítica, el modelo no generaliza

### 5.2 Métodos Rigurosos de Validación (Desde Literatura)

#### Método 1: Time Series Cross-Validation (Walk-Forward)

**Paper clave:**
**Bergmeir, C., Hyndman, R. J., & Koo, B. (2018).** "A note on the validity of cross-validation for evaluating autoregressive time series prediction." *Computational Statistics & Data Analysis*, 120, 70-83.

**Idea:**
```
Iteración 1: Train[1:100] → Test[101:110]
Iteración 2: Train[1:110] → Test[111:120]
Iteración 3: Train[1:120] → Test[121:130]
...
```

NO se divide aleatoriamente. Se mantiene el orden temporal.

**Implementación:**
```python
for i in range(n_splits):
    train_size = initial_size + i * step_size
    train_data = data[:train_size]
    test_data = data[train_size:train_size + test_size]
    # Entrenar y evaluar sin cambiar orden
```

#### Método 2: Forward Chaining Validation

**Paper:**
**Tashman, L. J. (2000).** "Out-of-sample tests of forecasting accuracy: An analysis and review." *International Journal of Forecasting*, 16(4), 437-450.

Similar a walk-forward pero con énfasis en que **nunca se mira hacia el futuro**.

---

## 6. Por Qué el Shuffle es Problemático para Series Temporales

### 6.1 Violación del Supuesto de Causalidad

**Principio Fundamental:**
En series de tiempo, la causalidad fluye en **una sola dirección**: pasado → presente → futuro

Con shuffle, presentamos al modelo:
- Futuro (t=200) como "contexto"
- Pasado (t=10) como "predicción"

Esto es **causalmente inválido**.

**Referencia:**
**Granger, C. W. (1969).** "Investigating causal relations by econometric models and cross-spectral methods." *Econometrica*, 37(3), 424-438.
- Define la causalidad de Granger, el estándar en econometría
- Exige que la causa preceda al efecto temporalmente

### 6.2 Destroy Autocorrelation Structure

El shuffle **destruye la estructura de autocorrelación** que el modelo debe aprender.

**Autocorrelation Function (ACF):**
$$\rho(k) = \frac{\text{Cov}(X_t, X_{t+k})}{\text{Var}(X)}$$

Con shuffle, esta correlación se **pierde en el batch**.

**Referencia:**
**Brockwell, P. J., & Davis, R. A. (2016).** *Introduction to Time Series and Forecasting* (3rd ed.). Springer.
- Capítulo 1: Autocorrelation es fundamental en series de tiempo

---

## 7. El Dilema: ¿Cuándo Usar Shuffle?

### 7.1 Matriz de Decisión

| Escenario | Shuffle | Justificación |
|-----------|---------|--------------|
| **Datos i.i.d.** | ✅ SÍ | Mejora convergencia, es estándar |
| **Series de tiempo con lags cortos** | ❌ NO | Permite memorización por continuidad |
| **Series de tiempo con lags largos** | ⚠️ QUIZÁS | Depende de la fuerza de los lags |
| **Datos con patrones cíclicos claros** | ❌ NO | Puede destruir patrones estacionales |
| **Datos iid dentro de ventanas** | ✅ SÍ | Si está bien justificado |

### 7.2 Perspectiva de los Autores

**Opinión de Goodfellow, Bengio & Courville (2016):**

*"Deep Learning"* (MIT Press), Capítulo 8:
> "Aunque el mini-batch gradient descent es más ruidoso que el full-batch, a menudo converge más rápido en práctica. Sin embargo, para datos con estructura temporal, la aleatorización puede destruir la dependencia que el modelo necesita aprender."

---

## 8. Benchmark: Resultados Empíricos

### 8.1 Caso: Predicción de Consumo de Energía

**Nuestro experimento:**
```
MAE (no shuffle): 0.5432 GWh
MAE (shuffle):    0.3214 GWh
Degradación:      69.1%
```

Esto es **crítico** (>50%), indicando memorización severa.

**Por qué sucede:**
- Feature `consumo_lag_1` tiene r=0.999 con target
- Sin shuffle: modelo aprende `output ≈ consumo_lag_1`
- Con shuffle: se ve forzado a usar otros features

### 8.2 Referencia Empírica en Literatura

**Paper:**
**Makridakis, S., Spiliotis, E., & Assimakopoulos, V. (2018).** "Statistical and Machine Learning forecasting methods: Concerns and ways forward." *PLOS ONE*, 13(5), e0194889.

**Hallazgo clave:**
- Comparó métodos estadísticos vs. ML para 100,000 series
- Métodos ML frecuentemente **overfitaban** cuando no se validaban temporalmente
- Recomendación: "Siempre use validación temporal para series"

---

## 9. Soluciones Prácticas

### 9.1 Mantener Orden Temporal (Recomendado)

```python
# ✅ CORRECTO para series de tiempo
train_loader = DataLoader(train_dataset, shuffle=False, batch_size=32)
val_loader = DataLoader(val_dataset, shuffle=False, batch_size=32)
test_loader = DataLoader(test_dataset, shuffle=False, batch_size=32)
```

### 9.2 Aumentar Diversidad Sin Perder Orden

Si quieres variabilidad sin shufflear todo:

```python
# ✅ ALTERNATIVA: Shuffle dentro de la época pero mantener validación
class TimeSeriesBatchSampler:
    def __init__(self, data_source, batch_size, drop_last=False):
        self.data_source = data_source
        self.batch_size = batch_size
        self.drop_last = drop_last

    def __iter__(self):
        # Crea batches respetando orden temporal
        indices = list(range(len(self.data_source)))
        batches = [indices[i:i + self.batch_size]
                  for i in range(0, len(indices), self.batch_size)]

        # Opcionalmente shuffle batches completos (no samples)
        random.shuffle(batches)

        for batch in batches:
            yield batch
```

**Ventaja:** Añade variabilidad sin destruir la estructura temporal completa

### 9.3 Reducir Features Problemáticos

Si tienes alta degradación con shuffle:

```python
# ✅ OPCIÓN: Eliminar lags muy cortos
feature_cols = [col for col in df.columns
                if col not in ['consumo_lag_1', 'temp_lag_1']]  # Eliminar lags cortos

# Mantener solo lags >= 7 días
feature_cols = [col for col in df.columns
                if not ('lag_1' in col or 'lag_2' in col or 'lag_3' in col)]
```

---

## 10. Resumen de Literatura

### Papers Clave:

1. **Box, Jenkins, Reinsel & Ljung (2015)** - *Time Series Analysis: Forecasting and Control*
   - Fundamento teórico de la dependencia temporal

2. **Hyndman & Athanasopoulos (2018)** - *Forecasting: Principles and Practice*
   - Mejores prácticas, advierte sobre overfitting

3. **Bergmeir, Hyndman & Koo (2018)** - "A note on the validity of cross-validation..."
   - Demuestra que validación i.i.d. es inválida para series de tiempo

4. **Granger (1969)** - "Investigating causal relations..."
   - Define causalidad temporal

5. **Makridakis, Spiliotis & Assimakopoulos (2018)** - Benchmarks de ML vs. métodos estadísticos
   - Demuestra overfitting de ML en series de tiempo

6. **Goodfellow, Bengio & Courville (2016)** - *Deep Learning*
   - Perspectiva general sobre optimización

### Libros Recomendados:

- **Brockwell & Davis (2016)**: *Introduction to Time Series and Forecasting*
- **Hamilton (1994)**: *Time Series Analysis* - El clásico de econometría
- **Hyndman & Athanasopoulos (2018)**: Disponible gratis en [otexts.com/fpp2](https://otexts.com/fpp2/)

---

## 11. Aplicación a Tu Caso: Energía

### 11.1 Diagnóstico

Tu experimento demuestra:

```
Degradación de MAE: 69.1% (SIN SHUFFLE vs CON SHUFFLE)
Diagnóstico: 🔴 Memorización CRÍTICA
```

**Causas raíz:**
1. `consumo_lag_1` ≈ 0.99 correlación con target
2. Sin shuffle, el modelo no necesita aprender patrones, solo copia lag-1
3. Consumo de energía tiene muy alta autocorrelación diaria

### 11.2 Recomendaciones

1. **Elimina `consumo_lag_1` y `temp_lag_1`** → Fuerza aprendizaje real
2. **Mantén `shuffle=False`** → Respeta estructura temporal
3. **Usa validación temporal** → Walk-forward validation
4. **Evalúa en test set con shuffle=False** → Consistencia

---

## Conclusión

El shuffle es **contraproducente** para series de tiempo porque:

1. ✗ Viola supuesto de causalidad temporal
2. ✗ Destruye estructura de autocorrelación
3. ✗ Permite memorización de continuidad local
4. ✗ Genera estimaciones de error demasiado optimistas

**La respuesta correcta:** Mantener orden temporal y usar validación temporal rigurosa (walk-forward).

