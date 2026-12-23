# Revisar una textura con el mismo procedimiento en otra malla

Herramientas de laboratorio, no una actualización ni un ajuste automático de la app. Dependen de NumPy, SciPy y Pillow; no descargan pesos ni llaman a servicios externos. La generación secundaria se hace antes, con el mismo preset PBR Large Balanced 512/10/2048, sin SR y con la misma malla. Para la ablación de difusión, mantener también la semilla. Una imagen de referencia dibujada no certifica el acabado físico.

    PY="$HOME/Library/Application Support/Modelr-Multiview/pbr-runtime/bin/python3"
    "$PY" revisar_modelo.py validar   ORIGINAL.glb JOB CAMARAS NUEVA_CARPETA
    "$PY" revisar_modelo.py pintura   ORIGINAL.glb JOB CAMARAS NUEVA_CARPETA
    "$PY" revisar_modelo.py contraste ORIGINAL.glb JOB CAMARAS NUEVA_CARPETA
    "$PY" revisar_modelo.py oclusion  ORIGINAL.glb JOB CAMARAS NUEVA_CARPETA

Desde scripts/pbr_fidelity, utilizar en cada ejecución una carpeta **distinta**, fuera de JOB/CAMARAS. El modelo original no se modifica. Un GLB solo no contiene los testigos de profundidad, las imágenes anteriores al bake ni la semilla: para revisar otra malla hacen falta sus capturas de Paint, no las de los ejemplos. Cuando falta un testigo no se debe inventar con una foto duplicada.

- **validar**: compara directamente posiciones, normales, UV e índices de cada triángulo entre GLB y tmesh. Comprueba seis siluetas y profundidades contra los buffers nativos y sondea UV→posición 3D. Extrae los mapas activos y valida formatos. No hace un GLB nuevo ni juzga la calidad artística. El reconocimiento de la imagen de referencia en cada dirección sigue siendo responsabilidad de quien prepara la captura.
- **pintura**: para un fallo que ya presenta el decoder (p. ej., pigmento asignado a otra pieza, adornos sin respaldo y una línea de pintura ausente). Usa los albedo.png y mr.png emitidos **después del worker final**, evalúa trazos respaldados por la guía y sólo corrige un acabado si la marca tiene un testigo en ese canal. En esta variante de difusión sólo admitir seis guías reales. No promover por una menor diferencia RGB global: también hay que revisar relieves y piezas que antes eran correctas. Ver diffusion/ y el historial de ablaciones.
- **contraste**: para bandas de valor en albedo sin iluminación; comprobar por separado las normales. Usa un segundo albedo en el mismo UV como propuesta. Rechaza pigmentos si pierden contornos respaldados por la guía; en cada superficie acepta sólo un cambio lento de luminosidad sin cruzar saltos marcados de acabado. Mantiene el MR incrustado original. Ver VALUE_TRANSFER.md.
- **oclusion**: para un hueco contaminado o una transición entre cámaras. La procedencia requiere testigos espaciales; el borde cubierto es un problema distinto del hueco. Si falta decoder-color.png o bake0.png, omite la corrección de costuras. Ver OCCLUSION_REPAIR.md.
- **Bandas estrechas con dos extremos**: para afinar una reparación ya establecida, usar bridge_fusion.py según BRIDGE_FUSION.md. No usarlo para inventar un segmento tapado ni como sustituto de la geometría. Si la superficie dental no existe o el registro incierto desplaza un adorno tanto como su propio grosor, abstenerse.

En las tres acciones que exportan, **experimental.glb** conserva los bytes de geometría/escena originales y sólo redirige el mapa previsto. **informe.json** se escribe el último tras verificar que los mapas activos son los pedidos; una carpeta sin informe no es una entrega terminada. **frente-a-guias/** y **luz-fija/** separan del diagnóstico los renders de albedo y PBR, incluido el control que cambia sólo un mapa cada vez. Las seis cámaras generadas por el modelo no equivalen a seis referencias suministradas: la auditoría señala explícitamente las guías ausentes.

### Partir del historial de Modelr
Con el Python del runtime PBR, ejecutar `ensayo_archivado.py listar` para identificar proyecto y generación. Ejemplo (sustituir los IDs y rutas):
```sh
"$p" "$s/ensayo_archivado.py" plan "$proyecto" "$generacion" "$glb_original" /tmp/prueba-nueva --accion pintura --variante interior
```
El plan sólo lee: comprueba preset, guías, geometría completa y ambos mapas del GLB. Cambiar plan por ejecutar para compilar en una carpeta nueva, capturar cámaras, repetir Paint con Metal y revisar el resultado. Requiere el checkout compilado de Modelr Multiview y el runtime local. No usar una copia reparada como si fuera el original. La variante narrow es experimental; no aplicarla en lote.

### Incisiones oscuras que nacen al corregir las cámaras
`revisar_modelo.py incisiones MODELO.glb JOB CAMARAS SALIDA_NUEVA` funciona sobre una copia de la misma malla pintada. Requiere albedo archivado, bake0/bake1 y las seis parejas original/corrected. No es un realce de detalle: busca marcas oscuras pequeñas que aparecen en la segunda etapa dentro de un detalle claro cerrado, contrasta el contexto con la guía y sólo recupera el color anterior si dos cámaras coincidían originalmente. Protege automáticamente todo texel distinto del albedo archivado e ignora líneas brillantes abiertas, ranuras que la guía sí respalda o cambios ya corregidos. No cambia MR. La captura del Centauro y el GLB 08 producen exactamente el GLB 09. Para revisar qué hizo, abrir informe.json, restauracion/testigos.json y luz-fija/.

### Costura localizada que se sabe del mismo material
Este flujo NO detecta qué debe ser pelaje u otro material. Sirve para una costura explícitamente señalada; no aplicarlo en lote ni sobre un cambio intencional de pigmento.
1. Ejecuta `preparar_costura.py MODELO.glb JOB CARPETA_NUEVA --elevacion -38 --azimut 298` con el Python del runtime. Se obtiene una vista sin luz y un JSON vinculado a la huella de la malla y del color. La cámara del ejemplo es ajustable.
2. En la copia del JSON introduce `trazos_xy` como lista de polilíneas con coordenadas [x,y] de esa imagen, origen arriba izquierda. Pasa `mismo_material` a true sólo si puedes confirmar que el trazo no cruza otra pieza o un límite de material. El radio es una fracción de la diagonal del modelo.
3. Ejecuta `costura_local.py MODELO.glb JOB JOB_DONANTE seleccion.json SALIDA_NUEVA --lock protegidos.png`. El donante debe tener idéntica malla y UV. La máscara opcional es L 2048×2048: cualquier valor distinto de cero protege ese texel. Sin máscara, se permite corregir lo que indique el trazo, incluso si estaba cubierto por una cámara. Revisa seleccion.png y el GLB desde ángulos distintos. El original y el acabado no se modifican.
4. Si el defecto es pequeño frente al radio, la brocha puede dañar más color del que repara. En siete defectos añadidos a texturas conocidas, el error total aumentó con la brocha amplia aunque desapareciera gran parte de la marca. No confundir la reproducción fiel de Centauro 11 con una garantía de mejora sobre otra malla.
5. Para una anomalía en **una sola orilla UV**, añade `--unilateral` al comando del paso 3. No combina esta operación con la brocha. Busca si la otra orilla, el interior de la primera y el donante corroboran la continuidad; sólo ajusta el lado discrepante. Conserva la máscara y los requisitos de selección del modo anterior. Si el informe indica «sin cambios», no crea un GLB redundante. No reemplaza una brocha para discontinuidades amplias en ambos lados ni corrige una sombra física.

### Franjas con el mismo motivo en dos vistas opuestas
`franjas_registradas.py MODELO.glb JOB CAMARAS_512 CAMARAS_1024 SALIDA_NUEVA` usa el albedo de JOB para detectar posibles franjas ausentes. Verifica malla/UV y calibración de las cámaras, cruza los pares de guías y vuelve a comprobar el albedo **actual** del GLB antes de proponer un cambio. No utiliza nombres de modelo, recortes ni colores prefijados. La captura 1024 debe generarse de forma nativa para la misma malla y con las mismas referencias: reescalar una captura 512 no sirve. Sólo abre las cámaras HD si el primer detector encuentra un par. Se abstiene en correspondencias ambiguas o propuestas en conflicto. Si no cambia ningún texel, sólo escribe informe.json. En ningún caso edita el GLB de entrada ni el mapa de acabado. Experimental; no se ha establecido que sea correcto transferir marcas que sólo existen en una cara.

### Ablación nativa: normales anteriores a la apertura UV
`bash scripts/pbr_fidelity/diffusion/build.sh /tmp/modelr-prueba-normales source-normals control` compila en una carpeta aislada. El ejecutable `control` admite malla de Shape, salida nueva, semilla, máximo de caras y 4/6 guías como el corredor base. Esta variante **no aplica** los parches de atención/difusión. Cambia únicamente las normales del receptor del bake PBR, después de generar y corregir las cámaras: usa el índice original devuelto por xatlas. No fusiona por proximidad, no cambia malla, UV o normales de exportación, ni infiere correspondencias para UV importadas. Puede cambiar cobertura, albedo **y MR**. Comprobar que los dos decodificadores, las vistas antes/después, la malla, los índices y las seis cámaras coinciden antes de interpretar el resultado. No es el nuevo modo predeterminado.

### Revisiones locales sucesivas de un atlas existente (laboratorio)

`patch_risk.py` elige qué parejas de píxeles reproyectados se aproximan a un salto nuevo y limita la mezcla con una propuesta suavizada al entorno 3D de esos testigos. Las posiciones deben estar en el mismo sistema normalizado que Paint; la función no calcula visibilidad, máscara de soporte ni pertenencia a una pieza. El llamante suministra sólo filas autorizadas y verifica aparte que nada cambie fuera de la zona. Un conjunto vacío de testigos conserva la propuesta sin suavizar: no equivale a aprobarla.

`python patch_review.py INFORMES_CONTRA_PADRE INFORMES_CONTRA_ORIGEN_DEL_BUCLE` lee los JSON por vista en `reserva-{1024,1280,1536}/vistas.json` y `bordes-{1024,1280,1536}/vistas.json` de cada carpeta. En ambos grupos, `padre` es el comparador que se usó al generar ese grupo de informes: en el segundo se deben recalcular los renders contra el atlas previo a las iteraciones, **no copiar los resultados del último paso**. Una mejora tiene que superar 12 en al menos una muestra a cada escala, sin pérdidas sobre ese umbral ni nuevos bordes fuertes. Se exigen las seis vistas y mediciones de ambos canales. El código de salida 0 significa que pasan estos controles de render, no que la malla, los materiales, la expresión o la fidelidad general estén aprobados. No genera builds ni publica GLB.

Pruebas: `python -m unittest -v test_patch_anchors test_patch_risk test_patch_review`.

### Proponer desde el atlas con Paint local (sonda, no app)

`review_decoder/main.swift` ejecuta la revisión PBR sobre una cápsula de seis recortes ya registrados. A diferencia de Paint inicial, codifica las proyecciones de **albedo y MR actuales**, añade ruido al nivel del último paso UniPC (t=99 de la planificación de 10 pasos) y predice las seis vistas con CFG 3. No modifica la malla, no pinta las UV por sí solo ni decide si el cambio mejora la textura. Se ha comparado la salida del ejecutable con el ensayo de referencia, no se ha conectado este código a la cola de la app.

Desde este directorio y con los productos Debug de MLX disponibles:

    bash review_decoder/compile-probe.sh /ruta/absoluta/nueva/sonda
    /ruta/absoluta/nueva/sonda/review-decoder CAPSULA PESOS SALIDA_NUEVA SEMILLA ATLAS_PROYECTADO
    python review_decoder/verify_proposal.py SALIDA_NUEVA SEMILLA

CAPSULA contiene para cada vista front/left/back/right/top/bottom una guía PNG de 512×512, y los controles -n.f32 y -p.f32 en el mismo sistema normalizado que el resto de la malla. ATLAS_PROYECTADO contiene los doce PNG de 512×512 -albedo y -mr reproyectados mediante los mismos rayos. Las imágenes deben corresponder al GLB y a la misma cápsula; el tamaño por sí solo no certifica el registro. SALIDA_NUEVA no debe existir: nunca reutilizar una salida parcial. El marcador proposal.json se escribe al final. Verificar los 24 archivos antes de comparar o transferir la propuesta a UV. Para una comparación pareada conservar semilla, geometría, seis guías, pesos y controles. Sólo cambia el previo condicionado.

Para comparar la revisión no condicionada y la condicionada de forma serial:

    python review_decoder/paired_review.py DECODER PESOS MALLA.glb CAPSULA PREVIO INDICIO CARPETA_NUEVA SEMILLA

Comprueba la huella del GLB y la procedencia de la cápsula en `PREVIO/fuentes.json`, los tamaños de las entradas y la igualdad del MR antes de iniciar la inferencia. Escribe request.json, registros separados y, **sólo si se verifican ambas salidas completas**, pair.json con las huellas de los píxeles. Nunca reanuda una carpeta a medias ni regenera la geometría. La ruta de pesos se registra, no su contenido; mantener los pesos fijos al comparar ensayos. Esta herramienta genera propuestas de vistas, no valida automáticamente la edición en UV.

`calibrated_view_fusion.py` compara observaciones que caen sobre los mismos texeles. Toma la incidencia respecto al eje ortográfico y el cambio en el error de detalle local; una vista oblicua o una predicción que se aleja del detalle de referencia no tiene el mismo peso que una vista nítida. Sólo calcula pesos: no mueve UV, no rellena partes ocultas y no exime de comprobar el resultado frente al atlas de partida. Para la ablación se separan el ajuste frontal solamente, el ajuste multivista uniforme y la fusión ponderada. Los dos primeros sirven para localizar una pérdida, no como entregas de pintura.

`fit_shared_uv.fit` ajusta un único cambio de valor en el atlas a observaciones bilineales de todas las vistas; las filas son los cuatro texeles realmente intersectados, no píxeles escogidos por cercanía. Puede ponderarse con `calibrated_view_fusion`. Requiere que el llamante haya verificado antes máscara, oclusión, soporte y registro, y que audite después las vistas completas y el historial acumulado. Las pruebas incluyen dos vistas con pesos diferentes que reconstruyen los mismos texeles y una observación sin respaldo que no puede cambiar la textura.

### Selección experimental de pigmento a partir del PBR ya renderizado

- `linear_atlas_mix.mix(parent, offers, weights)` mezcla **albedo** RGB8 en luz lineal con pesos locales no negativos de suma ≤1; el peso restante conserva el padre. No sirve para MR o normales. En una mezcla espacialmente uniforme se puede contrastar la combinación de las radiancias de los renders extremos con el render de la textura nueva. Verificarlo en el material importado, con las luces y el muestreo congelados. La concordancia uniforme no garantiza concordancia en los límites regionales ni preservación del contorno.
- `surface_adjacency.two_hops(job, source)` conserva sólo conexiones de caras verificables entre el receptor UV y la malla original: misma cara o hasta dos aristas indexadas, orientadas y de incidencia doble. Caras geométricas duplicadas no prestan conectividad. La estructura es dispersa; `neighbours` comprueba pares sin construir una matriz cuadrada densa. No es una máscara de visibilidad.
- `regional_omission.cohorts` reparte nodos solapados entre grupos; renderizar la composición sin cada grupo permite buscar casos en que **retirar** un cambio mejora una referencia. `dominant` identifica rayos en que un único nodo explica la mayoría del soporte omitido. Son omisiones de grupo, no pruebas causales individuales ni cámaras nuevas. Sólo aceptar una recomposición después de renderizarla y cotejar su detalle/soporte y las reservas frente a todos los atlas de la línea.
- `surface_gain_budget.solve` conserva la amplitud de las correcciones mientras cumple las cotas lineales suministradas, interpolando entre nodos de la superficie. La certificación es previa al redondeo y limitada a las filas suministradas. Incluso si el albedo cumple las reservas, una boca u ojo sin progreso no se declara reparado. Ninguno de estos módulos activa Paint ni sustituye un modelo.

Prueba local sin compilar la aplicación: `python -m unittest test_linear_atlas_mix test_surface_adjacency test_regional_omission test_surface_gain_budget`.

### Muestreo de la textura que realmente se renderiza (experimental)

Para aproximar un muestreador normalizado, el centro del texel está en `u*ancho-0.5, v*alto-0.5` (con la orientación de filas comprobada para ese receptor). Esto no redefine las coordenadas del autor ni desplaza el atlas. `pixel_area_uv.taps` integra varias muestras en el plano tangente de la proyección; el llamante debe excluir discontinuidades de UV/profundidad y píxeles no visibles. No reemplaza un render. Comparar por separado efecto de convención y de filtro: ver `control-integracion-huella-01/{tortuga,moto}.json` en los estudios; usar exactamente las mismas muestras para ambos controles.
- `paired_footprint_gate`: compara ganancias de albedo y material sobre la misma huella visible; dos bloques espaciales son corroboración dentro de una cámara, no dos cámaras. Una caída real tras recomponer obliga a revisar: cuatro esquinas en el centro no capturan necesariamente el área de un píxel.
- `signed_pixel_budget`: limita por separado contribuciones de cada signo, sin dar por supuesto que un texel que se retire seguirá compensando a otro. La garantía sólo cubre las filas lineales que se suministran.
- `surface_transition_counts`: auditoría por región visible en una vista; distingue mejora, retroceso, empate y cruces de la tolerancia de acierto. No agrega vistas en un único porcentaje ganador.

Pruebas sin compilar Paint: `python -m unittest test_pixel_area_uv test_signed_pixel_budget test_paired_footprint_gate test_surface_transition_counts`. Aunque las pruebas pasen, exigir mejora del **compuesto real**, comprobar otras vistas y repetir los controles frente al historial antes de promover.
