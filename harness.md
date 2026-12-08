# Harness de desarrollo y evaluación

Implementar un comando de verificación que ejecute estas pruebas desde un checkout limpio, con directorio temporal y semillas fijas. Usar el mismo comando en local y en integración continua. Un código de salida distinto de cero indica fallo. Separar las pruebas rápidas de la corrida de referencia y publicar los resultados de ambas antes de cerrar la entrega.

| Prueba | Caso y criterio de aceptación |
| --- | --- |
| Generación | Dos corridas con igual semilla y entorno fijado producen igual SHA-256. Otra semilla cambia al menos un precio. Releer con un lector LAS independiente y comparar índice, valores a la precisión escrita y cabecera. |
| Contrato | Mantener un LAS mínimo válido escrito a mano y variantes con versión desconocida, curva duplicada, fila corta, centinela y propósito ausente. Comprobar el error específico de cada variante. |
| Matemática | Precios 100, 110, 99 producen retornos 0.10 y −0.10. Quince pesos iguales producen HHI = 1/15. Una serie plana da volatilidad cero y Sharpe indefinido con motivo explícito. |
| Temporalidad | Cambiar solo precios posteriores al corte. Con igual semilla deben coincidir parámetros, pesos y decisiones anteriores al cambio dentro de tolerancia 1e−8. Verificar que los cortes, las ventanas de remuestreo y la selección de configuración respetan el orden temporal. |
| Restricciones | Verificar suma, cotas, HHI y límite VaR cuando esté activo. Inyectar pesos inválidos y fallo de convergencia. El núcleo marca el fallo y evita publicar la propuesta como válida. |
| Costos | Con pesos previos ya iguales al objetivo, el costo es cero. Para una compra de 100 UM y una venta de 100 UM a 5 pb por importe negociado, el costo total es 0.10 UM. |
| Extremo a extremo | Generar LAS, copiar solo ese archivo a otro directorio y ejecutar el núcleo sin red. Recargar el modelo guardado y reproducir sus pesos para la misma entrada. Comprobar métricas, huellas y ventanas en el informe. |
| Fallos operativos | Interrumpir antes de completar la escritura. El archivo final solo aparece tras validación y renombrado atómico. Un reintento y dos corridas concurrentes usan directorios aislados. |

## Evidencia de cada corrida

Emitir un manifiesto JSON versionado con identificador, versión del código y dependencias, semillas por componente, configuración efectiva, SHA-256 del LAS y del modelo, cortes temporales, tolerancias y estado por etapa. Guardar métricas por ventana y por estrategia en formato legible por máquina. Registrar recuentos de candidatos, estado del solver, restricciones activas y causas de rechazo. Asociar a cada fallo el comando de reproducción y el caso mínimo.

La CI instala las dependencias fijadas, ejecuta formato/análisis estático y pruebas de contrato, matemáticas e integración. La corrida de referencia conserva además el informe de evaluación y el manifiesto. Versionar un caso pequeño con resultados calculados a mano y tolerancias por métrica. Un cambio deliberado del resultado esperado necesita justificación ligada a una ecuación o decisión de diseño. Evaluar calidad por integridad del experimento, no por superar un Sharpe predeterminado.

