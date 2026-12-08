# Instrucciones de implementación para Antigravity

Leé primero [la especificación del modelo](roboadvisor-monte-carlo-pipeline.md). Usá sus secciones 1 a 6 como referencia matemática y su sección 7 como alcance ejecutable. En el resumen ya hay funciones expresadas como ecuaciones y algoritmos. Podés reutilizarlas, implementarlas o mejorarlas según tu criterio técnico. Antes de escribir otra versión, buscá implementaciones existentes. Para cada mejora sustantiva registrá la sección de origen, motivo, cambio de comportamiento, prueba y resultado. Las cifras de los estudios son ilustrativas.

## Ciclo de trabajo

1. Inspeccioná el repositorio, identificá comandos disponibles y ejecutá las pruebas existentes. Conservá el resultado inicial. Si el repositorio parte de cero, creá un entorno reproducible con dependencias fijadas y documentá un único comando de instalación.
2. Construí primero el generador y su lector de comprobación según [el contrato LAS](contrato-las.md). Cerrá esa etapa cuando el archivo pase la lectura independiente y las pruebas negativas.
3. Construí el núcleo con el LAS como única entrada de observaciones. Configuración, restricciones y semillas se pasan por separado. El núcleo debe poder ejecutarse en otro proceso y directorio, sin importar el generador ni acceder a su estado.
4. Aplicá [el protocolo de pruebas y evidencia](harness.md) en cada cambio. Ante un fallo, conservá el caso mínimo, corregí la causa y repetí la prueba y el recorrido completo. Si cambia el contrato, actualizá documentación, versión, lector y pruebas en el mismo cambio.
5. Entregá comandos reales de instalación, generación, entrenamiento/validación y verificación, con sus códigos de salida y rutas de artefactos. Diferenciá resultados medidos de trabajo pendiente.

## Prompt inicial

> Leé AGENTS.md y seguí los documentos vinculados. Implementá y comprobá el flujo de dos pasos de la sección 7. Entregá primero evidencia de que el LAS se genera y se puede volver a leer. Después usá ese archivo desde un proceso independiente para ajustar el modelo y evaluarlo fuera de muestra. Al terminar, mostrame los comandos para repetir la corrida y el informe frente a la cartera equiponderada.

