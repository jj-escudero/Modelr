# Investigación de fidelidad de Paint

Estado: investigación pausada; ninguna de las hipótesis recientes constituye una mejora visual generalista aceptada. No sustituir aprobados ni generar una build por estos resultados. Los criterios completos están en ACEPTACION.md; el diario y las rutas de las pruebas están en goal-archivo.md.

## Evidencia
La pérdida de detalle ocurre antes del horneado: en orco, robot y traje respectivamente, 344, 201 y 15 observaciones que fallan en ambas vistas generadas fallan también en el GLB nativo y en el mejor protegido. Son observaciones correlacionadas, no marcas independientes. La foto original las conserva; tras reducción a 512 quedan 344, 190 y 8. El remuestreo sólo explica una parte.

El ajuste isotrópico auxiliar mejoró el encaje de silueta y la lectura en la entrada, pero en el orco no produjo mejora material convincente: 371/753 transiciones frente a 370 nativo, con 260 falsos frente a 255. La lectura lineal de la representación interna de auxiliares introdujo numerosos falsos y falló en robot y traje. Separar croma y luminancia al reducir no recuperó señal neta.

La prueba H28 de ventana física conjunta en robot produjo 24/177 transiciones frente a 31 nativas y 40 del aprobado; perdió 17 de 30 previamente conservadas. Es una hoja del generador en la intersección visible, no un GLB ni una prueba de generalización. No promover.

## Límites y decisiones
No repetir sin evidencia nueva el refuerzo de alta frecuencia, fondo, normalización por foto, sesgos espaciales de atención, impulso o correctores de denoising, reencuadre isotrópico ni reconstrucción de pigmento a posteriori: los controles documentados identificaron falta de transferencia o regresiones. No inferir ausencia absoluta de información a partir del fracaso de un lector lineal.

TRELLIS.2 es una posible línea de investigación alternativa porque el condicionamiento y la generación actuales no colocan una parte de los detalles presentes en las fotos; no se ha demostrado aquí que lo resuelva. Comparar únicamente mediante las mismas referencias auténticas, geometría y criterios, sin rebajar aceptación. No se ha iniciado TRELLIS.2.

## Evidencias
Raíz local: ~/Workspace/Modelr-estudios/fidelidad/retexturizacion-integral/pigmento-pareado/continuidad/revision-nativa-desde-shape-01/
Índice y hashes: indice-de-pruebas-en-el-origen-23dic/; pruebas H25–H28: lector-espacial-de-marca-ausente-en-dos-vistas-01/, atribucion-del-primer-fallo-en-el-sensor-01/, reduccion-de-croma-independiente-de-luminancia-01/, ventana-fisica-conjunta-desde-shape-01/. Preservar fotos, mallas, GLB protegidos, comparativas y reglas.
