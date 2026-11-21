# src2: nuevo vocabulario, entrenamiento mejorado y ST-GCN

Versión 2 del pipeline. **No modifica `src/`** (la versión de la tesis actual sigue igual). Compara tres modelos con
el mismo protocolo de evaluación que `src/` (80 % / 20 % estratificado, 15 % de validación, semillas 1 a 5):

| Modelo | Script | Arquitectura |
|---|---|---|
| Conv1D (base) | `entrenar_conv1d.py` | La misma de `src/` (2 bloques convolucionales en el tiempo) |
| Conv2D TSSI (propuesto) | `entrenar_conv2d.py` | La misma de `src/` (3 bloques sobre la imagen esqueleto-temporal) |
| ST-GCN (nuevo) | `entrenar_stgcn.py` | Convolución sobre el grafo del esqueleto + convolución temporal, con conexiones aprendidas |
| ST-GCN de huesos (nuevo) | `entrenar_stgcn_huesos.py` | El mismo ST-GCN, pero cada articulación recibe su hueso (vector desde su articulación padre) |
| Ensamble | `ensamble.py` | Promedio de las probabilidades de modelos ya entrenados (p. ej. ST-GCN + ST-GCN de huesos + Conv2D) |

## Qué cambia respecto a `src/`

1. **Vocabulario nuevo (10 señas):** YO, CUANTO, CASA, PENSAR, VER, MUJER, COMER, SI, CAMINAR, MAMA (974 muestras).
   Se eligieron entre las glosas más frecuentes de los tres datasets. Se descartaron deícticos (IX, AHI, ESE, EL),
   deletreo (G-R) y glosas de un solo video (PORCENTAJE, PROTEINA). Entre 20 candidatas, se eligieron las 10 que
   menos se confundían entre sí en una validación cruzada preliminar de 5 particiones
   (`mejoras/cribado_vocabulario.py`). Antes se usaban QUE y BIEN; aquí se cambian por CUANTO y SI.
2. **Aumento de datos en línea (GPU):** cada lote recibe transformaciones nuevas en cada época (espejo, rotación,
   escala, desplazamiento, ruido, recorte y cambio de velocidad, borrado de una mano en un tramo). En `src/` se
   creaban 8 copias fijas.
3. **Entrenamiento:** AdamW (decaimiento de pesos 0.05), tasa One-Cycle (máximo 0.002), suavizado de etiquetas 0.1,
   lotes de 32 y 100 épocas fijas (sin parada temprana).
4. **Entrada más informativa:** posición + velocidad + forma de la mano respecto a la muñeca. La Conv1D recibe
   630 valores por fotograma, frente a 258 en `src/`. La Conv2D usa la misma TSSI de 9 canales.
5. **Preentrenamiento (opcional, recomendado):** el cuerpo del modelo se entrena antes con 4 881 señas de 373 glosas
   que **no** son del vocabulario. No hay fuga de datos: ninguna muestra de las 10 señas se usa en el
   preentrenamiento.
6. **Ensamble y TTA (opcional):** `--ensamble N` promedia N modelos con distinta inicialización y `--tta` promedia
   con la seña reflejada.

## Archivos

```
src2/
├── procesar_todo.py     # 1. landmarks de TODAS las glosas -> data2/X_todo.npy, y_todo.npy, src_todo.npy
├── preentrenar.py       # 2. preentrenamiento con las otras glosas -> data2/preentreno_<modelo>.pt
├── entrenar_conv1d.py   # 3. evaluación final Conv1D (5 semillas)
├── entrenar_conv2d.py   # 3. evaluación final Conv2D TSSI (5 semillas)
├── entrenar_stgcn.py    # 3. evaluación final ST-GCN (5 semillas)
├── entrenar_stgcn_huesos.py  # 3. evaluación final ST-GCN de huesos (5 semillas)
├── ensamble.py          # 4. combina modelos ya entrenados (promedio de probabilidades por semilla)
├── comparar.py          # 4. tabla con todos los resultados de data2/
├── graficos.py          # 5. gráficos de desempeño -> data2/graficos/
├── comun.py             # VOCABULARIO, CONFIG, carga, partición, entrenamiento, evaluación y CSV
├── modelos.py           # Conv1D, Conv2D, ST-GCN y la preparación de la entrada de cada uno
├── augmentation.py      # aumento de datos en línea (GPU)
├── normalizar.py, keypoints.py, eaf.py   # copias de src/ (normalización, MediaPipe, anotaciones ELAN)
```

## Cómo ejecutarlo (desde la carpeta `modelo/`, con el entorno activado)

```bash
# 1. Landmarks (unos 20 min con 10 procesos). YA ESTÁN GENERADOS en data2/, así que este paso se puede saltar.
python src2/procesar_todo.py --procesos 10

# 2. Preentrenamiento (una vez por modelo; unos minutos cada uno en GPU)
python src2/preentrenar.py --modelo conv1d
python src2/preentrenar.py --modelo conv2d
python src2/preentrenar.py --modelo stgcn

# 3. Evaluación final (5 semillas). Si existe el preentrenamiento, se usa automáticamente.
python src2/entrenar_conv1d.py
python src2/entrenar_conv2d.py
python src2/entrenar_stgcn.py

# 4. Ensamble de modelos distintos (sin volver a entrenar; usa data2/probs_<nombre>.npz)
python src2/preentrenar.py --modelo stgcn_huesos
python src2/entrenar_stgcn_huesos.py
python src2/ensamble.py --modelos stgcn_pre stgcn_huesos_pre
python src2/ensamble.py --modelos stgcn_pre stgcn_huesos_pre conv2d_pre

# Tabla comparativa
python src2/comparar.py

# 5. Gráficos (curvas, matriz de confusión, desempeño por seña y comparación) -> data2/graficos/
python src2/graficos.py                        # todos los modelos entrenados
python src2/graficos.py --modelos stgcn_pre    # solo el ST-GCN preentrenado
```

Variantes útiles (cada una se guarda con su propio nombre y no reemplaza a las demás):

```bash
python src2/entrenar_stgcn.py --semillas 1            # prueba rápida con una sola partición
python src2/entrenar_conv2d.py --sin-preentreno       # efecto del preentrenamiento -> conv2d
python src2/entrenar_stgcn.py --ensamble 5            # ensamble de 5 modelos -> stgcn_pre_ens5
python src2/entrenar_conv2d.py --ensamble 5 --tta     # ensamble + seña reflejada -> conv2d_pre_ens5_tta
python src2/entrenar_conv2d.py --epocas 100 --lr 0.001 --sufijo _lr1e-3
```

Archivos generados en `data2/` (mismo formato que `src/`): `resultados_<nombre>.csv`, `por_sena_<nombre>.csv`,
`matriz_<nombre>.csv`, `historial_<nombre>.csv` y `modelo_<nombre>.pt` (pesos de la primera semilla).

**Pérdida en las curvas:** el modelo se entrena con suavizado de etiquetas (0.1), pero el historial guarda la pérdida
REAL (entropía cruzada sin suavizado) en entrenamiento y validación, para que ambas curvas sean comparables (con la
pérdida suavizada, el entrenamiento nunca baja de ~0.5 aunque acierte todo). `ensamble.py` también informa la pérdida
real del ensamble.

## Resultados esperados (orientativos)

Con el vocabulario anterior y este entrenamiento, en pruebas de 3 semillas (`mejoras/`), la Conv2D preentrenada
llegó a ~80 % y el ST-GCN sin preentrenar a ~80 %. Para el vocabulario nuevo, la validación cruzada preliminar
estimó ~83 % con un ST-GCN de 20 clases sin preentrenar. Con 10 clases, preentrenamiento y ensamble se espera
superar esa cifra, pero **aún no se ha medido con las 5 semillas**.
