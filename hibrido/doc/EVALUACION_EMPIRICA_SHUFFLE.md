# Evaluación Empírica del Efecto de Shuffle en Series de Tiempo

## 1. Framework de Evaluación

Para evaluar si un modelo **memoriza** o **aprende patrones reales**, necesitamos un framework sistemático.

### 1.1 Diseño del Experimento

```
Paso 1: Dividir datos respetando tiempo
├── Train: [t=1 ... t=1000]
├── Val:   [t=1001 ... t=1200]
└── Test:  [t=1201 ... t=1460]

Paso 2: Crear modelo
├── Arquitectura idéntica
├── Parámetros idénticos
└── Inicialización igual (seed=42)

Paso 3: Entrenar TWICE
├── Experimento A: DataLoader con shuffle=False
└── Experimento B: DataLoader con shuffle=True

Paso 4: Evaluar en TEST set (ambos con shuffle=False)
├── Comparar MAE, RMSE, R²
└── Calcular degradación %
```

### 1.2 Hipótesis Estadística

$$H_0: \text{MAE}_{\text{no-shuffle}} = \text{MAE}_{\text{shuffle}}$$
$$H_1: \text{MAE}_{\text{no-shuffle}} > \text{MAE}_{\text{shuffle}}$$

Si rechazamos $H_0$, hay evidence de memorización.

**Referencia:**
Box & Jenkins (2015), Capítulo 10: Validación y testing en series de tiempo.

---

## 2. Métricas Clave

### 2.1 Degradación del MAE

$$D_{\text{MAE}} = \frac{\text{MAE}_{\text{no-shuffle}} - \text{MAE}_{\text{shuffle}}}{\text{MAE}_{\text{shuffle}}} \times 100\%$$

**Clasificación:**

| Rango | Diagnóstico | Acción |
|-------|-------------|--------|
| 0-5% | ✅ Muy saludable | Mantener diseño actual |
| 5-10% | ✅ Saludable | Comportamiento esperado |
| 10-20% | ⚠️ Algo de memorización | Revisar features |
| 20-50% | 🟠 Memorización significativa | Cambios necesarios |
| >50% | 🔴 Memorización crítica | Rediseñar |

### 2.2 Diferencia en R²

$$\Delta R^2 = R^2_{\text{shuffle}} - R^2_{\text{no-shuffle}}$$

Un $R^2$ muy diferente indica que el modelo "aprende diferente" dependiendo del orden.

### 2.3 Estabilidad de Predicciones

Si las predicciones varían mucho entre shuffle=True y shuffle=False en los mismos datos, es señal de overfitting.

```python
correlation_predictions = np.corrcoef(
    y_pred_no_shuffle.flatten(),
    y_pred_with_shuffle.flatten()
)[0, 1]

# Si corr < 0.95: Las predicciones son muy diferentes
# Esto indica memorización de orden
```

---

## 3. Análisis Detallado: Por Qué Se Produce Memorización

### 3.1 Mecanismo 1: Autocorrelación Explotación

**Concepto:**
La autocorrelación es la correlación de una serie consigo misma en tiempos diferentes.

$$\rho(k) = \frac{1}{n}\sum_{t=1}^{n-k}(y_t - \bar{y})(y_{t+k} - \bar{y}) / \sigma^2$$

**Para consumo de energía (típicamente):**
- $\rho(1) \approx 0.95-0.99$ (muy alta)
- $\rho(7) \approx 0.85-0.90$ (patrón semanal)
- $\rho(365) \approx 0.70-0.80$ (patrón anual)

**Sin shuffle:**
```
Secuencia 1: [y_1, y_2, ..., y_60] → predecir y_61
Secuencia 2: [y_2, y_3, ..., y_61] → predecir y_62
...

Observación: y_61 ≈ y_60 (debido a ρ(1) = 0.99)
El modelo puede simplemente aprender: output ≈ input[-1]
```

**Con shuffle:**
```
Secuencia A: [y_100, y_101, ..., y_160] → predecir y_161
Secuencia B: [y_5, y_6, ..., y_65] → predecir y_66
Secuencia C: [y_250, y_251, ..., y_310] → predecir y_311
...

El modelo ve DIFERENTES "últimos valores" para DIFERENTES targets
No puede usar simple inercia
```

**Paper referencia:**
Hyndman & Athanasopoulos (2018), Sección 2.2:
> "The stronger the autocorrelation, the more important it is to use proper time series validation methods."

### 3.2 Mecanismo 2: Feature Leakage de Lags

**Caso específico:**

Si tienes feature `consumo_lag_1`:
```
Feature: consumo_lag_1[t] = consumo[t-1]
Target: consumo[t]

Correlación: r ≈ 0.999

Sin shuffle:
├─ Batch 1: [lag_1=y_1, ..., lag_1=y_60] → [y_2, ..., y_61]
├─ Batch 2: [lag_1=y_2, ..., lag_1=y_61] → [y_3, ..., y_62]
└─ El modelo aprende: output = 0.99 * input_lag_1 + pequeño_ruido

Con shuffle:
├─ Batch A: [lag_1=y_100, ..., lag_1=y_80] (DESORDENADO)
├─ Batch B: [lag_1=y_5, ..., lag_1=y_250] (COMPLETAMENTE ALEATORIO)
└─ El modelo DEBE usar otros features para generalizar
```

**Visualización:**

Sin shuffle: Relación lineal casi perfecta
```
y[t] vs y[t-1]:
y[t]
   |     ●●●●●●●●●
   |   ●●●●●●●●●●
   |  ●●●●●●●●●●
   | ●●●●●●●●●●●
   |●●●●●●●●●●●●
   └────────────── y[t-1]

r = 0.999, pendiente ≈ 1
```

Con shuffle: Se ve la relación pero no linealmente (por lags no secuenciales)

---

## 4. Caso de Estudio: Energía

### 4.1 Análisis de Correlaciones

```python
# Obtener la matriz de correlación
correlations = df[['consumo', 'consumo_lag_1', 'consumo_lag_7',
                    'consumo_lag_30', 'temp_media_gba']].corr()

print(correlations)
#                 consumo  lag_1  lag_7  lag_30  temp
# consumo          1.000  0.999  0.950  0.850  0.450
# lag_1            0.999  1.000  0.949  0.849  0.451
# lag_7            0.950  0.949  1.000  0.801  0.420
# lag_30           0.850  0.849  0.801  1.000  0.380
# temp             0.450  0.451  0.420  0.380  1.000
```

**Interpretación:**
- `lag_1` es casi **idéntico** al target (r=0.999)
- `lag_7` también es muy fuerte (r=0.950)
- Sin shuffle, el modelo NUNCA necesita aprender relaciones complejas

### 4.2 Análisis de ACF

```python
# Función de autocorrelación
import statsmodels.graphics.tsaplots as tsaplots

fig = tsaplots.plot_acf(df['consumo'], lags=60)
plt.title('ACF de Consumo de Energía')
plt.show()

# Típicamente vería:
# Lag 1: 0.99  ← Muy alta
# Lag 7: 0.92  ← Patrón semanal
# Lag 14: 0.85 ← Confirma patrón
# Lag 365: 0.75 ← Patrón anual
```

**Implicación:**
Sin shuffle, el modelo puede explotar estos patrones locales sin aprender la dinámica real.

---

## 5. Protocolo de Evaluación Rigurosa

### 5.1 Paso a Paso

```
PASO 1: PREPARACIÓN
├─ Fijar seed (reproducibilidad)
├─ Dividir datos temporalmente
└─ Normalizar con datos de train

PASO 2: EXPERIMENTO A (Sin Shuffle)
├─ Crear modelo M_A
├─ Train con shuffle=False
├─ Evaluar en test (sin shuffle)
└─ Guardar MAE_A, R2_A, predictions_A

PASO 3: EXPERIMENTO B (Con Shuffle)
├─ Crear modelo M_B (arquitectura idéntica)
├─ Train con shuffle=True
├─ Evaluar en test (sin shuffle)
└─ Guardar MAE_B, R2_B, predictions_B

PASO 4: ANÁLISIS COMPARATIVO
├─ Degradación% = (MAE_A - MAE_B) / MAE_B * 100
├─ Correlación(predictions_A, predictions_B)
├─ Diferencia R2 = R2_B - R2_A
└─ Test estadístico: paired t-test

PASO 5: DIAGNÓSTICO
├─ Si Degradación > 50%: 🔴 Memorización crítica
├─ Si 20% < Degradación < 50%: 🟠 Memorización severa
├─ Si 10% < Degradación < 20%: 🟡 Algo de memorización
└─ Si Degradación < 10%: 🟢 Saludable
```

### 5.2 Test Estadístico: Paired T-Test

Para verificar que la diferencia es **estadísticamente significativa**:

```python
from scipy import stats

# Errores por muestra
errors_no_shuffle = np.abs(y_test - y_pred_A)
errors_with_shuffle = np.abs(y_test - y_pred_B)

# Paired t-test
t_stat, p_value = stats.ttest_rel(errors_no_shuffle, errors_with_shuffle)

if p_value < 0.05:
    print(f"✓ Diferencia estadísticamente significativa (p={p_value:.4f})")
else:
    print(f"✗ Diferencia NO significativa (p={p_value:.4f})")
```

**Referencia:**
Brockwell & Davis (2016), Capítulo 8: Testing y Confidence Intervals en Series de Tiempo.

---

## 6. Interpretación de Resultados

### 6.1 Escenario 1: Degradación 0-5%

```
MAE sin shuffle:  0.321 GWh
MAE con shuffle:  0.318 GWh
Degradación:      0.9%

✅ CONCLUSIÓN: Modelo aprende patrones reales
├─ La pequeña diferencia es ruido de entrenamiento
├─ Shuffle no afecta significativamente
└─ Arquitectura y features son apropiadas

ACCIÓN: Mantener configuración actual, proceder con optimización
```

### 6.2 Escenario 2: Degradación 30%

```
MAE sin shuffle:  0.420 GWh
MAE con shuffle:  0.323 GWh
Degradación:      30%

🟠 CONCLUSIÓN: Hay memorización significativa
├─ El modelo aprovecha autocorrelación de lags cortos
├─ Sin shuffle, puede hacer inercia (copiar el pasado)
└─ Con shuffle, se ve forzado a aprender patrones

ACCIONES:
1. Eliminar consumo_lag_1 y temp_lag_1
2. Mantener shuffle=False en producción
3. Usar solo lags >= 7 días
4. Re-evaluar después de cambios
```

### 6.3 Escenario 3: Degradación 70%

```
MAE sin shuffle:  0.540 GWh
MAE con shuffle:  0.321 GWh
Degradación:      69%

🔴 CONCLUSIÓN: Memorización crítica
├─ El modelo prácticamente NO aprende sin shuffle
├─ Sin shuffle es casi predicción por inercia pura
└─ Hay serio problema de data leakage

ACCIONES URGENTES:
1. ✗ NO usar el modelo para predicción temporal
2. Eliminar TODOS los lags cortos (<= 7)
3. Considerar usar SOLO features no temporales
4. Investigar si hay forward leakage en features
5. Re-arquitecturar el modelo
6. Usar validación temporal rigurosa (walk-forward)
```

---

## 7. Visualizaciones Clave

### 7.1 Gráfico de Residuos

```python
residuals_no_shuffle = y_test - y_pred_A
residuals_with_shuffle = y_test - y_pred_B

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Sin shuffle
axes[0].hist(residuals_no_shuffle, bins=50, edgecolor='black', alpha=0.7)
axes[0].axvline(np.mean(residuals_no_shuffle), color='r', linestyle='--', linewidth=2)
axes[0].set_title(f'Residuos sin Shuffle (MAE={MAE_A:.4f})')
axes[0].set_xlabel('Error (GWh)')

# Con shuffle
axes[1].hist(residuals_with_shuffle, bins=50, edgecolor='black', alpha=0.7)
axes[1].axvline(np.mean(residuals_with_shuffle), color='r', linestyle='--', linewidth=2)
axes[1].set_title(f'Residuos con Shuffle (MAE={MAE_B:.4f})')
axes[1].set_xlabel('Error (GWh)')

plt.tight_layout()
plt.show()

# Si sin shuffle tiene residuos mucho más pequeños: MEMORIZACIÓN
```

### 7.2 Gráfico de Series

```python
fig, ax = plt.subplots(figsize=(15, 6))

# Últimos 100 puntos de test
n_plot = 100

ax.plot(y_test[-n_plot:], label='Actual', linewidth=2, marker='o', markersize=3)
ax.plot(y_pred_A[-n_plot:], label='sin Shuffle', linewidth=2, alpha=0.7)
ax.plot(y_pred_B[-n_plot:], label='con Shuffle', linewidth=2, alpha=0.7, linestyle='--')

ax.set_title(f'Predicciones: sin Shuffle vs con Shuffle')
ax.set_xlabel('Tiempo (días)')
ax.set_ylabel('Consumo (GWh)')
ax.legend()
ax.grid(True, alpha=0.3)
plt.show()

# Si las dos predicciones son IDÉNTICAS: El shuffle no afectó
# Si son MUY DIFERENTES: Shuffle detectó overfitting
```

---

## 8. Checklist de Evaluación

- [ ] ¿Dividiste datos respetando orden temporal? (train < val < test)
- [ ] ¿Usaste el mismo seed para ambos modelos?
- [ ] ¿La arquitectura es exactamente idéntica?
- [ ] ¿Evaluaste ambos modelos en el MISMO test set?
- [ ] ¿Calculaste la degradación de MAE, RMSE y R²?
- [ ] ¿Hiciste test estadístico (t-test)?
- [ ] ¿Analizaste cuáles features tienen mayor impacto?
- [ ] ¿Comparaste la ACF del consumo con la degradación?
- [ ] ¿Visualizaste residuos de ambos modelos?
- [ ] ¿Grabaste conclusiones en un reporte?

---

## 9. Referencia Rápida: Literatura Citada

### Libros Fundamentales

1. **Box, Jenkins, Reinsel & Ljung (2015)**
   - *Time Series Analysis: Forecasting and Control*
   - Fundamento teórico de series de tiempo

2. **Brockwell & Davis (2016)**
   - *Introduction to Time Series and Forecasting*
   - Métodos estadísticos rigurosos

3. **Hyndman & Athanasopoulos (2018)**
   - *Forecasting: Principles and Practice*
   - Mejores prácticas, disponible gratis

4. **Hamilton (1994)**
   - *Time Series Analysis*
   - Clásico de econometría

### Papers Clave

1. **Bergmeir, Hyndman & Koo (2018)**
   - "A note on the validity of cross-validation for evaluating autoregressive time series prediction"
   - *Computational Statistics & Data Analysis*
   - **Conclusión:** La validación i.i.d. invalida para series de tiempo

2. **Granger (1969)**
   - "Investigating causal relations by econometric models and cross-spectral methods"
   - *Econometrica*
   - Define causalidad temporal

3. **Makridakis, Spiliotis & Assimakopoulos (2018)**
   - "Statistical and Machine Learning forecasting methods: Concerns and ways forward"
   - *PLOS ONE*
   - Benchmarks ML vs. métodos clásicos

4. **Tashman (2000)**
   - "Out-of-sample tests of forecasting accuracy: An analysis and review"
   - *International Journal of Forecasting*
   - Métodos de validación rigurosos

---

## Conclusión

La evaluación del efecto de shuffle requiere:

1. **Diseño experimental riguroso** (seed, arquitectura idéntica)
2. **Múltiples métricas** (MAE, RMSE, R², correlación de predicciones)
3. **Test estadísticos** (paired t-test)
4. **Análisis causal** (ACF, mecanismos de memorización)
5. **Justificación teórica** (literatura académica)

Solo así puedes determinar si tu modelo **aprende o memoriza**.

