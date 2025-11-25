# Índice de Contenidos - Modelo Transformer para Forecasting de Temperatura

## 📖 Tabla de Contenidos

### 🚀 Comenzar Aquí

1. **[RESUMEN_PROYECTO.txt](RESUMEN_PROYECTO.txt)**
   - Visión general completa del proyecto
   - Estructura de archivos
   - Características principales
   - Comandos útiles
   - Próximos pasos

2. **[GUIA_INICIO_RAPIDO.md](GUIA_INICIO_RAPIDO.md)** ⭐ RECOMENDADO PARA NUEVOS USUARIOS
   - 3 pasos para empezar
   - Uso del script de predicción
   - Interpretación de resultados
   - Solución de problemas
   - Características avanzadas

### 📚 Documentación Detallada

3. **[README.md](README.md)**
   - Descripción arquitectónica completa
   - Parámetros del modelo
   - Ejemplos de uso
   - Personalización del modelo
   - Referencias bibliográficas

### 💻 Código Principal

4. **[temperatura_transformer.ipynb](temperatura_transformer.ipynb)** 🔥 NOTEBOOK PRINCIPAL
   - Implementación completa del modelo
   - Carga y exploración de datos
   - Definición de arquitectura Transformer
   - Entrenamiento paso a paso
   - Evaluación con múltiples métricas
   - 6 visualizaciones automáticas
   - Predicción futura (72 pasos)

   **Secciones:**
   - 1. Cargar y Explorar Datos
   - 2. Arquitectura del Transformer
   - 3. Preparar Datos
   - 4. Entrenar Modelo
   - 5. Evaluar Modelo
   - 6. Visualizaciones
   - 7. Predicción en Futuro
   - 8. Análisis de Errores
   - 9. Información del Modelo

5. **[comparacion_modelos.ipynb](comparacion_modelos.ipynb)**
   - Comparación con métodos baseline
   - Naive forecasting
   - Seasonal naive
   - Moving average
   - Análisis comparativo
   - Tablas de resultados
   - Gráficos de comparación

   **Baselines Incluidos:**
   - Naive (última observación)
   - Seasonal Naive (patrón estacional)
   - Moving Average (promedio móvil)
   - Transformer (el modelo)

### 🐍 Herramientas y Scripts

6. **[predict.py](predict.py)** - Script CLI para predicciones rápidas

   **Uso:**
   ```bash
   # Predicción simple
   python predict.py

   # Con visualización
   python predict.py --visualize

   # Predicción de 48 pasos
   python predict.py --steps 48 --visualize

   # Guardar en CSV
   python predict.py --output predicciones.csv
   ```

   **Opciones disponibles:**
   - `--model-path`: Ruta del modelo
   - `--data-path`: Ruta de los datos
   - `--temp-column`: Columna de temperatura
   - `--steps`: Número de pasos a predecir
   - `--visualize`: Mostrar gráfico
   - `--output`: Archivo de salida

7. **[ejemplos_uso.py](ejemplos_uso.py)** - 10 ejemplos de uso avanzado
   - Cargar modelo entrenado
   - Predicción en batch
   - Predicción iterativa
   - Análisis de atención
   - Comparación de predicciones
   - Predicción con datos nuevos
   - Fine-tuning del modelo
   - Ensemble de modelos
   - Diagnóstico del modelo
   - Gestión de checkpoints

   **Ejecución:**
   ```bash
   python ejemplos_uso.py
   ```

### ⚙️ Configuración

8. **[config.json](config.json)**
   - Parámetros del modelo
   - Configuración de entrenamiento
   - Rutas de datos
   - Parámetros de evaluación

   **Estructura:**
   ```json
   {
     "model": { ... },
     "training": { ... },
     "data": { ... },
     "evaluation": { ... },
     "paths": { ... }
   }
   ```

---

## 🎯 Guías Rápidas por Objetivo

### "Quiero empezar rápidamente"
→ Lee: **GUIA_INICIO_RAPIDO.md** + Ejecuta: **temperatura_transformer.ipynb**

### "Quiero entender la arquitectura"
→ Lee: **README.md** + Sección 2 de **temperatura_transformer.ipynb**

### "Quiero hacer predicciones"
→ Usa: **predict.py** o Sección 7 de **temperatura_transformer.ipynb**

### "Quiero comparar con otros modelos"
→ Ejecuta: **comparacion_modelos.ipynb**

### "Quiero código avanzado"
→ Ve: **ejemplos_uso.py** (10 ejemplos)

### "Quiero personalizar el modelo"
→ Modifica: Parámetros en **temperatura_transformer.ipynb** o **config.json**

---

## 📊 Flujo de Trabajo Recomendado

```
1. Leer RESUMEN_PROYECTO.txt (2 min)
         ↓
2. Leer GUIA_INICIO_RAPIDO.md (10 min)
         ↓
3. Ejecutar temperatura_transformer.ipynb (30-60 min)
         ↓
4. Analizar resultados y gráficos (10 min)
         ↓
5. Ejecutar comparacion_modelos.ipynb (20 min)
         ↓
6. Usar predict.py para nuevas predicciones (5 min)
         ↓
7. Explorar ejemplos_uso.py para técnicas avanzadas (20 min)
         ↓
8. Personalizar modelo según necesidades (variable)
```

---

## 🔍 Búsqueda por Tema

### Modelos y Arquitectura
- README.md → Sección "Arquitectura del Transformer"
- temperatura_transformer.ipynb → Sección 2
- ejemplos_uso.py → Ejemplo 4 (Análisis de Atención)

### Entrenamiento
- temperatura_transformer.ipynb → Sección 4
- config.json → Parámetros de training

### Evaluación y Métricas
- temperatura_transformer.ipynb → Sección 5
- comparacion_modelos.ipynb → Sección 5

### Visualización
- temperatura_transformer.ipynb → Sección 6
- comparacion_modelos.ipynb → Sección 7

### Predicción
- predict.py (herramienta principal)
- temperatura_transformer.ipynb → Sección 7
- ejemplos_uso.py → Ejemplos 2, 3, 6

### Comparación con Baselines
- comparacion_modelos.ipynb (completo)
- ejemplos_uso.py → Ejemplo 5

### Optimización Avanzada
- ejemplos_uso.py → Ejemplo 7 (Fine-tuning)
- ejemplos_uso.py → Ejemplo 8 (Ensemble)

### Diagnóstico
- ejemplos_uso.py → Ejemplo 9 (Diagnóstico)
- temperatura_transformer.ipynb → Sección 8

---

## 📈 Tamaño de Archivos

| Archivo | Tamaño | Tipo | Descripción |
|---------|--------|------|------------|
| temperatura_transformer.ipynb | 26 KB | Notebook | Modelo principal |
| comparacion_modelos.ipynb | 15 KB | Notebook | Comparación baselines |
| ejemplos_uso.py | 15 KB | Python | Ejemplos avanzados |
| README.md | 6.0 KB | Markdown | Documentación |
| GUIA_INICIO_RAPIDO.md | 7.2 KB | Markdown | Guía rápida |
| RESUMEN_PROYECTO.txt | 15 KB | Texto | Resumen completo |
| predict.py | 7.1 KB | Python | Script CLI |
| config.json | 953 B | JSON | Configuración |
| **TOTAL** | **~104 KB** | - | - |

---

## 🚀 Requisitos

**Software:**
- Python 3.7+
- Jupyter Notebook o JupyterLab

**Librerías Python:**
```bash
pip install torch numpy pandas scikit-learn matplotlib seaborn scipy
```

**Datos:**
- train_data.csv (en ../data/)
- val_data.csv (en ../data/)
- test_data.csv (en ../data/)

---

## 🔗 Links Internos

- [Ir a RESUMEN_PROYECTO.txt](RESUMEN_PROYECTO.txt)
- [Ir a GUIA_INICIO_RAPIDO.md](GUIA_INICIO_RAPIDO.md)
- [Ir a README.md](README.md)
- [Ir a temperatura_transformer.ipynb](temperatura_transformer.ipynb)
- [Ir a comparacion_modelos.ipynb](comparacion_modelos.ipynb)
- [Ir a predict.py](predict.py)
- [Ir a ejemplos_uso.py](ejemplos_uso.py)
- [Ir a config.json](config.json)

---

## ❓ Preguntas Frecuentes

**P: ¿Por dónde empiezo?**
R: Lee GUIA_INICIO_RAPIDO.md y ejecuta temperatura_transformer.ipynb

**P: ¿Cómo hago predicciones?**
R: Usa `python predict.py --visualize` o Sección 7 del notebook

**P: ¿Cómo comparo con otros modelos?**
R: Ejecuta comparacion_modelos.ipynb

**P: ¿Qué parámetros cambiar?**
R: Ve ejemplos en README.md → Personalización

**P: ¿Cómo usar con mis propios datos?**
R: Ve ejemplos_uso.py → Ejemplo 6

**P: ¿Cómo hacer fine-tuning?**
R: Ve ejemplos_uso.py → Ejemplo 7

---

## 📞 Soporte

Para problemas específicos, consulta:
- **Errores de importación**: GUIA_INICIO_RAPIDO.md → Solucionar problemas
- **Predicciones mala calidad**: README.md → Personalización
- **GPU issues**: GUIA_INICIO_RAPIDO.md → Solucionar problemas
- **Ejemplos avanzados**: ejemplos_uso.py

---

## 📝 Notas

- Este proyecto implementa un Transformer desde cero (sin librerías de terceros para la arquitectura)
- Incluye comparación automática con métodos baseline
- Generación automática de 6 visualizaciones
- Completamente documentado y comentado
- Listo para producción (con ajustes)

---

## 🎓 Sobre el Autor

**Proyecto:** Modelo Transformer para Forecasting de Temperatura
**Autor:** Carlos (Maestría en Inteligencia Artificial)
**Fecha:** Noviembre 2024
**Institución:** AAII (Maestría en IA)

---

**¡Listo para empezar! 🚀**

Comienza leyendo [GUIA_INICIO_RAPIDO.md](GUIA_INICIO_RAPIDO.md)
