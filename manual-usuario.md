# 🌿 Manual de Usuario - SIVIM Relevé IA Classifier

## Bienvenido al Clasificador de Relevés Vegetales

Esta aplicación web clasifica automáticamente inventarios vegetales (relevés fitosociológicos) en **asociaciones fitosociológicas** o **hábitats** utilizando Inteligencia Artificial.

---

## 📋 Tabla de Contenidos

1. [¿Qué hace esta aplicación?](#qué-hace-esta-aplicación)
2. [Antes de empezar](#antes-de-empezar)
3. [Preparar tus datos](#preparar-tus-datos)
4. [Cómo usar la aplicación](#cómo-usar-la-aplicación)
5. [Interpretar los resultados](#interpretar-los-resultados)
6. [Análisis de Interpretabilidad](#análisis-de-interpretabilidad)
7. [Preguntas Frecuentes](#preguntas-frecuentes)
8. [Solución de Problemas](#solución-de-problemas)

---

## 🎯 ¿Qué hace esta aplicación?

Esta herramienta te permite:

- ✅ **Clasificar relevés vegetales** de forma automática
- ✅ **Identificar asociaciones fitosociológicas** según la región geográfica
- ✅ **Determinar hábitats** (solo para Catalunya y Aragón)
- ✅ **Obtener las 3 predicciones más probables** para cada relevé
- ✅ **Descargar resultados en CSV** para análisis posterior
- ✅ **Generar análisis de interpretabilidad** (especies indicadoras)

---

## 📍 Antes de empezar

### Regiones Disponibles

La aplicación funciona con datos de las siguientes regiones:

| Región | Clasificación Disponible |
|--------|--------------------------|
| 🏔️ **Catalunya–Aragó** | Asociaciones + Hábitats |
| 🌄 **Andalucía** | Asociaciones |
| 🏝️ **Balears** | Asociaciones |
| 🌋 **Canaries** | Asociaciones |
| 🌲 **Euskadi–Navarra–Rioja** | Asociaciones |
| 🦅 **Extremadura–Castilla Mancha** | Asociaciones |
| 🏰 **Madrid–Castilla León** | Asociaciones |
| ⛰️ **Pirineus** | Asociaciones |
| 🇵🇹 **Portugal** | Asociaciones |
| 🌊 **Valencia–Murcia** | Asociaciones |
| 🗺️ **Iberia (Modelo Global)** | Asociaciones |

**⚠️ Importante:** Selecciona la región que corresponde geográficamente con tu inventario para obtener resultados precisos.

---

## 📝 Preparar tus datos

### Formato del archivo

Tu archivo debe ser un **archivo de texto (.txt)** con el siguiente formato:

```
Releve_ID,Cobertura,Nombre_Especie
INV001,5,Quercus_ilex
INV001,3,Brachypodium_retusum
INV001,1,Thymus_vulgaris
INV002,7,Fagus_sylvatica
INV002,4,Ilex_aquifolium
INV002,2,Vaccinium_myrtillus
```

### Reglas importantes

#### 1️⃣ **Sin encabezado (header)**
❌ **INCORRECTO:**
```
Releve_ID,Cobertura,Especie
INV001,5,Quercus_ilex
```

✅ **CORRECTO:**
```
INV001,5,Quercus_ilex
```

#### 2️⃣ **Tres columnas separadas por comas**

- **Columna 1**: ID del relevé (puede ser cualquier texto único)
- **Columna 2**: Cobertura en escala Van der Maarel (números: 1, 2, 3, 5, 7, 9)
- **Columna 3**: Nombre científico de la especie

#### 3️⃣ **Nombres de especies con guión bajo**

❌ **INCORRECTO:**
```
INV001,5,Quercus ilex
INV001,3,Pinus sylvestris
```

✅ **CORRECTO:**
```
INV001,5,Quercus_ilex
INV001,3,Pinus_sylvestris
```

**Regla:** Reemplaza los espacios en los nombres científicos con guiones bajos (`_`)

#### 4️⃣ **Escala de cobertura Van der Maarel**

Utiliza **únicamente** estos valores numéricos:

| Valor | Cobertura |
|-------|-----------|
| **1** | < 1% |
| **2** | 1 - 5% |
| **3** | 5 - 12% |
| **5** | 12 - 25% |
| **7** | 25 - 50% |
| **9** | > 50% |

❌ **INCORRECTO:** `INV001,15,Quercus_ilex` (15 no es válido)

✅ **CORRECTO:** `INV001,5,Quercus_ilex` (usar 5 para 15% de cobertura)

### Ejemplo completo de archivo válido

```
P001,5,Quercus_ilex
P001,3,Pistacia_lentiscus
P001,2,Rosmarinus_officinalis
P001,1,Thymus_vulgaris
P002,7,Fagus_sylvatica
P002,5,Ilex_aquifolium
P002,3,Acer_pseudoplatanus
P002,2,Vaccinium_myrtillus
P003,9,Posidonia_oceanica
P003,3,Cymodocea_nodosa
```

Este archivo contiene **3 relevés** (P001, P002, P003) con múltiples especies cada uno.

---

## 🚀 Cómo usar la aplicación

### Paso 1: Seleccionar la región

1. En el desplegable **"Region"**, selecciona la zona geográfica de tus relevés
2. Elige la región más específica posible (ej: "Catalunya–Aragó" en lugar de "Iberia")

![Selección de región](https://via.placeholder.com/600x100/4CAF50/FFFFFF?text=1.+Seleccionar+Región)

### Paso 2: Seleccionar el tipo de clasificación

1. En el desplegable **"Target"**, elige:
   - **Association**: Para clasificación fitosociológica (disponible en todas las regiones)
   - **Habitat**: Para clasificación de hábitats (⚠️ solo disponible si seleccionaste "Catalunya–Aragó")

![Selección de target](https://via.placeholder.com/600x100/2196F3/FFFFFF?text=2.+Seleccionar+Association+o+Habitat)

### Paso 3: Subir tu archivo

1. Haz clic en el botón **"Choose File"** o **"Seleccionar archivo"**
2. Busca y selecciona tu archivo `.txt`
3. Verifica que el nombre del archivo aparece junto al botón

![Subir archivo](https://via.placeholder.com/600x100/FF9800/FFFFFF?text=3.+Subir+archivo+.txt)

### Paso 4: Ejecutar la clasificación

1. Haz clic en el botón **"Upload and Predict"**
2. Espera mientras el sistema procesa tus datos (puede tardar 10-30 segundos)
3. El botón mostrará "Predicting..." durante el proceso

![Ejecutar clasificación](https://via.placeholder.com/600x100/9C27B0/FFFFFF?text=4.+Click+Upload+and+Predict)

### Paso 5: Ver los resultados

Los resultados aparecerán en una tabla con la siguiente información:

| Columna | Descripción |
|---------|-------------|
| **Releve ID** | Identificador de tu relevé |
| **Prediction Code** | Código numérico de la asociación/hábitat |
| **Readable Name** | Nombre científico de la asociación/hábitat |
| **Top 1 Probability** | Probabilidad (confianza) de la predicción principal |
| **Top 3** | Las 3 predicciones más probables con sus probabilidades |

![Resultados](https://via.placeholder.com/800x200/607D8B/FFFFFF?text=Tabla+de+Resultados)

---

## 📊 Interpretar los resultados

### Entendiendo las probabilidades

- **0.90 - 1.00** (90-100%): ✅ Clasificación muy confiable
- **0.70 - 0.89** (70-89%): ⚠️ Clasificación confiable, revisar especies
- **0.50 - 0.69** (50-69%): ⚠️ Clasificación incierta, verificar manualmente
- **< 0.50** (< 50%): ❌ Baja confianza, requiere revisión experta

### Ejemplo de interpretación

```
Releve ID: P001
Prediction Code: 0234
Readable Name: Festuco-Ononidetum striatae
Top 1 Probability: 0.8532 (85.32%)
```

**Interpretación:** El relevé P001 tiene un **85.32% de probabilidad** de pertenecer a la asociación *Festuco-Ononidetum striatae*. Esta es una predicción confiable.

### Top 3 predicciones

El sistema siempre muestra las 3 clasificaciones más probables:

```
1. Festuco-Ononidetum striatae (0.8532) ← Más probable
2. Aphyllantho-Brachypodietum ramosi (0.0921)
3. Helictotricho-Seslerietum (0.0234)
```

Si la diferencia entre la 1ª y 2ª predicción es pequeña (< 10%), considera revisar manualmente.

---

## 🔬 Análisis de Interpretabilidad

### ¿Qué es la interpretabilidad?

El análisis de interpretabilidad te muestra **qué especies** influyen más en cada predicción. Es útil para:

- ✅ Validar científicamente las predicciones
- ✅ Identificar especies indicadoras
- ✅ Detectar especies conflictivas o atípicas
- ✅ Mejorar tus inventarios futuros

### Cómo generar el análisis

1. **Configura los parámetros** (opcional):
   - **IG steps**: Número de pasos de análisis (50 por defecto, aumentar para mayor precisión)
   - **Top N**: Cuántas especies mostrar (20 por defecto)

2. Haz clic en **"Download Interpretability"**

3. **Confirma la acción** (el proceso puede tardar 1-5 minutos)

4. Se descargará un archivo **ZIP** con:
   - 📊 Archivos **Excel** (uno por cada asociación/hábitat predicho)
   - 📈 Gráficos **PNG** con visualizaciones

### Contenido del archivo ZIP

```
interpretability_catalunya_arago_association.zip
├── README.txt
├── excels/
│   ├── 0234_feature_importance.xlsx
│   ├── 0156_feature_importance.xlsx
│   └── ...
└── figures/
    ├── 0234_top20_features.png
    ├── 0156_top20_features.png
    └── ...
```

### Estructura del Excel (3 hojas)

#### Hoja 1: All_Features
Lista completa de todas las especies ordenadas por importancia (de mayor a menor contribución).

#### Hoja 2: Top_Positive
Especies que **FAVORECEN** la predicción de esa asociación/hábitat.

**Ejemplo:**
```
Especie: Festuca_gautieri
Attribution: 0.245
```
✅ La presencia de *Festuca gautieri* aumenta la probabilidad de clasificar como *Festuco-Ononidetum*.

#### Hoja 3: Top_Negative
Especies que **DESFAVORECEN** la predicción.

**Ejemplo:**
```
Especie: Quercus_ilex
Attribution: -0.187
```
❌ La presencia de *Quercus ilex* reduce la probabilidad de clasificar como *Festuco-Ononidetum*.

### Gráficos PNG

Visualización de barras mostrando las **Top N especies** más importantes (positivas y negativas).

- **Barras a la derecha** (positivas): Especies indicadoras
- **Barras a la izquierda** (negativas): Especies excluyentes

---

## 📥 Descargar resultados en CSV

### Paso a paso

1. Después de obtener predicciones, haz clic en **"Download CSV"**
2. Se descargará un archivo: `{region}_{target}_predictions.csv`
3. Abre el archivo con Excel, LibreOffice o cualquier programa de hojas de cálculo

### Formato del CSV

```csv
"Releve ID","Prediction Code","Readable Name","Top1 Probability","Top3"
"P001","0234","Festuco-Ononidetum striatae","0.8532","0234 (0.8532); 0198 (0.0921); 0156 (0.0234)"
"P002","0198","Aphyllantho-Brachypodietum","0.7234","0198 (0.7234); 0234 (0.1523); 0167 (0.0512)"
```

### Usar los resultados en análisis

El CSV es compatible con:
- 📊 Excel / Google Sheets
- 📈 R (lectura con `read.csv()`)
- 🐍 Python Pandas (`pd.read_csv()`)
- 📉 SPSS / STATA

---

## ❓ Preguntas Frecuentes

### 1. ¿Puedo subir archivos en otros formatos?

**No.** Solo archivos `.txt` o `.csv` en formato texto plano. No se aceptan Excel (.xlsx), Word (.docx) ni otros formatos binarios.

### 2. ¿Cuántos relevés puedo clasificar a la vez?

No hay límite estricto, pero se recomienda:
- **Clasificación normal**: Hasta 500 relevés
- **Con interpretabilidad**: Hasta 100 relevés (el proceso es más lento)

### 3. ¿Qué pasa si una especie no es reconocida?

Las especies **no presentes** en el universo de entrenamiento del modelo se filtran automáticamente. El sistema utiliza solo las especies conocidas para hacer la predicción.

### 4. ¿Por qué "Habitat" está desactivado?

La clasificación de hábitats solo está disponible para la región **Catalunya–Aragó**. Si seleccionas otra región, solo verás la opción "Association".

### 5. ¿Puedo usar nombres comunes de plantas?

**No.** Debes usar **nomenclatura científica** (género + especie) en formato binomial. Ejemplos:
- ✅ `Quercus_ilex`
- ❌ `Encina`

### 6. ¿Los resultados son definitivos?

Los resultados son **orientativos** y deben ser **validados por un experto**. La IA es una herramienta de apoyo, no reemplaza el criterio fitosociológico.

### 7. ¿Se guardan mis datos en el servidor?

**No.** El procesamiento es temporal. Tus archivos y resultados **no se almacenan** en el servidor después de la sesión.

### 8. ¿Qué navegador debo usar?

La aplicación funciona en navegadores modernos:
- ✅ Google Chrome (recomendado)
- ✅ Firefox
- ✅ Microsoft Edge
- ✅ Safari
- ⚠️ Internet Explorer (no soportado)

---

## 🛠️ Solución de Problemas

### Error: "Prediction failed"

**Causas comunes:**
1. **Formato incorrecto** → Revisa que tu archivo siga el formato exacto (3 columnas, sin header)
2. **Caracteres especiales** → Asegúrate de usar guiones bajos en los nombres
3. **Archivo corrupto** → Guarda el archivo como .txt con codificación UTF-8

**Solución:** Verifica tu archivo con un editor de texto simple (Notepad, Notepad++).

### Error: "No releves found after preprocessing"

**Causa:** Ninguna de las especies en tu archivo es reconocida por el modelo.

**Solución:**
1. Verifica que los nombres científicos sean correctos
2. Revisa que uses guiones bajos: `Quercus_ilex` no `Quercus ilex`
3. Asegúrate de haber seleccionado la región correcta

### La tabla de resultados no aparece

**Solución:**
1. Espera unos segundos más (archivos grandes tardan más)
2. Refresca la página y vuelve a intentarlo
3. Revisa la consola del navegador (F12) para ver errores

### El botón "Download CSV" no funciona

**Solución:**
1. Asegúrate de que las predicciones se hayan completado (debe aparecer la tabla)
2. Permite las descargas en tu navegador si están bloqueadas
3. Prueba con otro navegador

### Interpretabilidad tarda mucho o falla

**Causas:**
- Archivo demasiado grande (>100 relevés)
- Muchas clases predichas diferentes

**Solución:**
1. Divide tu archivo en partes más pequeñas
2. Reduce el número de relevés
3. Ten paciencia: el proceso puede tardar hasta 5 minutos

---

## 📞 Soporte y Contacto

Si encuentras problemas no mencionados aquí:

1. **Revisa este manual** completamente
2. **Verifica el formato** de tu archivo una vez más
3. **Consulta el repositorio** del proyecto en GitHub
4. **Contacta al administrador** si el problema persiste

---

## ✅ Checklist antes de subir tu archivo

Antes de hacer clic en "Upload and Predict", verifica:

- [ ] El archivo es formato `.txt` o `.csv`
- [ ] **No tiene encabezado** (header)
- [ ] Tiene exactamente **3 columnas** separadas por comas
- [ ] Los nombres de especies usan **guiones bajos** (`_`)
- [ ] La cobertura usa valores Van der Maarel: **1, 2, 3, 5, 7, 9**
- [ ] Seleccionaste la **región correcta** geográficamente
- [ ] Seleccionaste **Association** o **Habitat** según necesidad
- [ ] El archivo tiene al menos **1 relevé completo**

---

## 🎓 Consejos de Experto

### Para mejores resultados:

1. **Inventarios completos**: Incluye todas las especies presentes, no solo las dominantes
2. **Coberturas precisas**: Estima coberturas lo más exactamente posible
3. **Nomenclatura actualizada**: Usa nombres científicos actualizados (consulta The Plant List)
4. **Región específica**: Usa el modelo regional más específico, no el global
5. **Verificación cruzada**: Compara las predicciones con claves fitosociológicas tradicionales

### Interpretación científica:

- Una **alta probabilidad** (>90%) sugiere un relevé típico de la asociación
- **Probabilidades medias** (70-90%) pueden indicar comunidades de transición
- **Baja confianza** (<70%) puede señalar comunidades atípicas, degradadas o en ecotono
- Usa el **Top 3** para identificar posibles asociaciones relacionadas o vicariantes

---

## 📚 Recursos Adicionales

- **Escala Van der Maarel**: [Braun-Blanquet J. (1964). Pflanzensoziologie]
- **Nomenclatura**: [The Plant List](http://www.theplantlist.org/)
- **Fitosociología**: [European Vegetation Survey (EVS)](http://euroveg.org/)

---

**¡Gracias por usar SIVIM Relevé IA Classifier!** 🌿

*Última actualización: Noviembre 2025*
