# Informe Técnico del Proyecto Integrador: Ingesta, Limpieza y Feature Engineering

**Asignatura:** Fundamentos de Análisis y Preprocesamiento de Datos  
**Programa:** Máster en Big Data & Business Intelligence  
**Repositorio:** `Assignatura4` (`notebooks/01_eda_limpieza.ipynb`)

---

## 1. Paso 01: Descripción del Dataset, Fuente y Clasificación de Variables

### 1.1 Fuente y Contexto de Negocio
Para el desarrollo del proyecto se seleccionó el **Brazilian E-Commerce Public Dataset by Olist**, publicado en la plataforma *Kaggle* por el marketplace brasileño Olist. El conjunto de datos contiene información real y anonimizada de aproximadamente **100.000 pedidos comerciales** realizados entre los años **2016 y 2018** a través de múltiples vendedores en Brasil.

El objetivo de negocio consiste en evaluar cómo los factores logísticos (tiempos de envío, retrasos respecto a la fecha estimada y costos de flete) impactan en la satisfacción final del cliente medida a través de las puntuaciones de reseña (*review score*).

### 1.2 Arquitectura Relacional Inicial (9 Tablas)
En lugar de partir de un único archivo plano, los datos se encuentran normalizados en **9 tablas relacionales en formato `.csv`**:

| Tabla Original | Registros (Filas) | Columnas | Valores `NaN` | Duplicados Exactos | Función en el Modelo |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `olist_orders_dataset` | 99.441 | 8 | 4.908 | 0 | Tabla central de pedidos, estados y marcas temporales. |
| `olist_order_items_dataset` | 112.650 | 7 | 0 | 0 | Detalle de ítems por pedido, precios y costos de flete. |
| `olist_order_payments_dataset` | 103.886 | 5 | 0 | 0 | Métodos de pago, cuotas y valor abonado por pedido. |
| `olist_order_reviews_dataset` | 99.224 | 7 | 145.903 | 0 | Calificaciones (1 a 5 estrellas) y comentarios de clientes. |
| `olist_customers_dataset` | 99.441 | 5 | 0 | 0 | Identificadores de cliente, código postal, ciudad y estado. |
| `olist_products_dataset` | 32.951 | 9 | 2.448 | 0 | Categoría en portugués, dimensiones físicas y peso. |
| `product_category_name_translation` | 71 | 2 | 0 | 0 | Diccionario de traducción de categorías al inglés. |
| `olist_sellers_dataset` | 3.095 | 4 | 0 | 0 | Ubicación geográfica (ciudad y estado) de los vendedores. |
| `olist_geolocation_dataset` | 1.000.163 | 5 | 0 | 261.831 | Coordenadas (latitud/longitud) por prefijo de código postal. |

### 1.3 Clasificación de Variables por Naturaleza
Tras la consolidación, las variables principales del dataset analítico se clasifican según su tipología estadística:

* **Cuantitativas Continuas:** `price`, `freight_value`, `payment_value`, `product_weight_g`, `product_length_cm`, `product_height_cm`, `product_width_cm`, `customer_lat`, `customer_lng`, `dias_retraso`, `tiempo_entrega_dias`, `ratio_flete_precio`, `ticket_item`.
* **Cuantitativas Discretas:** `order_item_id`, `payment_installments`, `product_photos_qty`, `product_name_lenght`, `product_description_lenght`, `review_score` (escala ordinal discreta de 1 a 5).
* **Categóricas Nominales (Baja/Media Cardinalidad):** `order_status`, `payment_type`, `customer_state`, `seller_state`, `product_category_name_english`.
* **Binarias / Dicotómicas:** `entrega_tardia` (`0` = entregado a tiempo o adelantado; `1` = entregado con retraso).
* **Temporales (`datetime64`):** `order_purchase_timestamp`, `order_approved_at`, `order_delivered_carrier_date`, `order_delivered_customer_date`, `order_estimated_delivery_date`, `shipping_limit_date`.

---

## 2. Paso 02: Preprocesamiento, Limpieza e Ingeniería de Características

Siguiendo las buenas prácticas de inmutabilidad y trazabilidad de la asignatura, todas las operaciones se ejecutaron sobre copias explícitas (`df.copy()`), preservando intactos los archivos originales en `data/`.

### 2.1 Pre-agregación y Unificación Relacional (`pd.merge`)
* **Justificación técnica:** Las tablas `payments`, `reviews` y `geolocation` presentan relaciones de uno a muchos ($1:N$) respecto a `order_id` y al código postal (además de contener 261.831 coordenadas duplicadas en `geolocation`). Realizar un `merge` directo multiplicaría artificialmente las filas de ítems y sesgaría los estadísticos.
* **Solución aplicada:** Se agruparon previamente (`groupby().agg()`) los pagos sumando el importe total por pedido, las reseñas calculando la puntuación media por pedido y la geolocalización tomando la mediana de latitud/longitud por prefijo postal. Posteriormente se ejecutaron uniones `LEFT JOIN` a partir de la tabla de ítems consolidada (`112.650 filas × 37 columnas`).

### 2.2 Auditoría Cuantitativa de Valores Faltantes (`NaN`) Antes de la Limpieza
Antes de aplicar cualquier técnica de eliminación o imputación, se auditó el dataset unificado (`df_merged` — **112.650 filas × 37 columnas**) para localizar exactamente qué variables presentaban valores ausentes, su volumen y su origen estructural:

| Grupo de Variables con `NaN` | Columnas Afectadas | Origen del Problema (Causa Raíz) | Estrategia Aplicada y Justificación Técnica |
| :--- | :--- | :--- | :--- |
| **1. Trazabilidad Logística** | `order_delivered_customer_date`, `order_delivered_carrier_date`, `order_approved_at` | **Ausencia estructural por estado del pedido:** Pedidos con estado `canceled`, `shipped`, `invoiced` o `processing` aún no habían sido entregados al cliente final (o fueron cancelados antes del envío). | **Filtrado por regla de negocio + `dropna`:** Se filtró `order_status == 'delivered'` y se descartaron los registros residuales (< 0,02%) sin fecha real de entrega o aprobación, ya que sin fecha de entrega es matemáticamente imposible calcular `dias_retraso`. |
| **2. Variable Objetivo (`review_score`)** | `review_score` | Pedidos cuya encuesta de satisfacción no fue respondida o no se vinculó en la tabla de reseñas (~0,8% en pedidos entregados). | **Eliminación puntual (`dropna`):** Al ser la variable respuesta principal del contraste de hipótesis, imputarla introduciría sesgo artificial en la distribución de calificaciones. |
| **3. Taxonomía de Producto** | `product_category_name`, `product_category_name_english` | Productos registrados en el catálogo de Olist sin categoría asignada (~1,4% de los ítems) o sin traducción en el diccionario auxiliar. | **Imputación categórica explícita (`fillna`):** Se asignó `"sin_categoria"` y `"uncategorized"`. Eliminar estas filas habría supuesto perder más de 1.500 ventas reales válidas. |
| **4. Atributos Físicos y Metadatos** | `product_weight_g`, `product_length_cm`, `product_height_cm`, `product_width_cm`, `product_name_lenght`, `product_description_lenght`, `product_photos_qty` | Fichas técnicas incompletas cargadas por los vendedores en ~1,4% de los ítems (y 18 registros puntuales sin peso/dimensiones). | **Imputación por mediana (`fillna(median)`):** Dado que el peso y dimensiones presentan fuerte asimetría positiva (paquetes muy pesados), la mediana es un estimador robusto que evita distorsionar la distribución. |
| **5. Geolocalización y Pagos Residuales** | `customer_lat`, `customer_lng`, `geolocation_zip_code_prefix`, `payment_value` (3 ítems) | Códigos postales nuevos o rurales no mapeados en `geolocation` (~0,26%) y 1 pedido sin registro en `payments`. | **Imputación por mediana** en coordenadas y **depuración final (`dropna`)** de los 10 registros residuales (< 0,01%) para garantizar **0 `NaN` (100% de completitud)** sin riesgo de propagación aritmética. |

#### Trazabilidad del Volumen de Registros (Balance de Limpieza)
* **Dataset unificado inicial (`df_merged`):** `112.650` registros × `37` columnas.
* **Tras filtrar pedidos entregados (`delivered`) y depurar nulos críticos en fechas/reseñas:** `109.347` registros (retención del **97,07%** del volumen original; `10` `NaN` residuales detectados).
* **Tras depuración final (`dropna`) de los 10 registros residuales:** `109.343` registros × `36` columnas (tras eliminar la clave redundante `geolocation_zip_code_prefix`) y **0 valores `NaN` (100,0% de completitud)**.

> **Reflexión Analítica (Sesgo vs. Volumen Útil):** Al combinar el filtrado lógico de negocio (`delivered`) con la imputación por mediana en dimensiones/coordenadas y etiquetas explícitas en categorías, se logró conservar el **97,06% del volumen útil** de transacciones eliminando por completo el riesgo matemático de propagación de `NaN` en operaciones posteriores.

### 2.3 Conversión de Tipos y Optimización de Memoria (`dtypes`)
1. **Parseo temporal:** Las 6 columnas de fechas se convirtieron de texto (`object`) a formato estándar `datetime64[ns]` mediante `pd.to_datetime(..., errors="coerce")`.
2. **Optimización categórica:** Las columnas cualitativas de baja cardinalidad (`order_status`, `payment_type`, `customer_state`, `seller_state`, `product_category_name_english`) se convirtieron al tipo `category` para reducir el consumo de memoria y acelerar las agrupaciones.

### 2.4 Detección y Mitigación de Outliers (Boxplot e IQR)
* **Diagnóstico:** Mediante inspección gráfica (*Boxplots*) y el criterio del Rango Intercuartílico ($IQR = Q_3 - Q_1$), se detectó que la variable `price` ($Q_1 = 39,90\text{ R\$}$, $Q_3 = 134,17\text{ R\$}$, $IQR = 94,27\text{ R\$}$, límite superior $Q_3 + 1,5 \times IQR = 275,57\text{ R\$}$) presenta **8.093 valores atípicos (7,40%)** en la cola derecha, alcanzando un máximo de $6.735,00\text{ R\$}$. Un patrón similar de fuerte asimetría positiva se observó en `freight_value`.
* **Decisión metodológica:** Al tratarse de transacciones reales de productos de alto valor (electrónica, muebles, electrodomésticos) y no de errores de captura o valores imposibles, **no se eliminaron registros** para preservar la integridad económica del marketplace. En su lugar, se aplicaron dos técnicas de mitigación:
  1. **Transformación logarítmica (`np.log1p`):** Creación de `price_log` y `freight_log` para comprimir la escala de la cola derecha y estabilizar la varianza en análisis paramétricos.
  2. **Winsorizing (`scipy.stats.mstats.winsorize`):** Acotamiento de extremos al 1% inferior y superior (`limits=[0.01, 0.01]`) en `price_winsor`.

### 2.5 Feature Engineering y Exportación
Se generaron **7 variables derivadas** orientadas a responder las preguntas de negocio (llevando el dataset a **46 columnas**):
* `dias_retraso`: Diferencia en días exactos entre la entrega real al cliente y la fecha estimada (`> 0` indica retraso; `< 0` indica entrega anticipada).
* `entrega_tardia`: Indicador binario (`1` si `dias_retraso > 0`, `0` en caso contrario).
* `tiempo_entrega_dias`: Tiempo total transcurrido desde la compra hasta la recepción del paquete.
* `ratio_flete_precio`: Porcentaje que representa el costo de envío respecto al precio del producto (`(freight_value / price) * 100`).
* `ticket_item`: Importe total del ítem (`price + freight_value`).
* `mes_compra` y `dia_semana_compra`: Componentes temporales extraídos para análisis de estacionalidad.

Finalmente, el dataset depurado (**109.343 filas × 46 columnas**, **0 `NaN`**) se exportó con `index=False` a `data/olist_clean.csv`.