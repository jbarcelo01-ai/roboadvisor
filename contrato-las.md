# Contrato del archivo de intercambio

**Perfil financiero v1 sobre Log ASCII Standard 2.0.** Un archivo representa una trayectoria multiactivo. Cada fila es el cierre de una rueda sintética y cada columna de precios representa el mismo activo durante toda la trayectoria. El generador y el núcleo comparten este contrato. [Especificación CWLS, revisión 2017](https://www.cwls.org/wp-content/uploads/2017/02/Las2_Update_Jan2017.pdf)

| Sección | Contenido exigido |
| --- | --- |
| ~Version | VERS 2.0 y WRAP NO. |
| ~Well | Campos obligatorios de CWLS, identificando la corrida como sintética. STRT, STOP y STEP en la misma unidad NA que INDEX. Desde 0 hasta T−1 con paso 1. NULL igual a −999.25. Escribir signo menos ASCII. |
| ~Curve | INDEX.NA seguido de P001.UM a PNNN.UM en orden de activo. Cada descripción identifica el activo ficticio. UM significa unidad monetaria sintética común. |
| ~Parameter | SCHEMA = 1, SEED, NROWS, NASSETS, GENVER y CALENDAR = SESSION252. El índice cuenta ruedas simuladas, con 252 ruedas por año. |
| ~Other | Texto legible con descripción, finalidad, método generador, origen sintético, granularidad, universo y limitaciones. |
| ~ASCII | Una línea por rueda, un espacio o más entre valores, punto decimal, notación decimal fija, precios positivos finitos. |

Escribir cabecera y datos en ASCII con finales CRLF. Usar la sintaxis de campos LAS `MNEM.UNIDAD valor : descripcion`. Identificar el conjunto y su uso dentro de la cabecera aunque se distribuya el archivo por sí solo. Ejemplo de la sección narrativa:

```text
~Other
Descripcion: Serie sintetica de precios de cierre de 15 activos ficticios.
Finalidad: Ajustar y validar por orden temporal un asignador de carteras.
Metodo: Modelo de factores con dos regimenes y volatilidad condicional.
Frecuencia: Una observacion por rueda simulada. Precios en UM.
Alcance: Experimento reproducible, sin datos de operaciones reales.
```

### Obligaciones del lector

Validar versión LAS y perfil, campos requeridos, unicidad y orden de curvas, número de columnas y filas, extremos e incremento del índice y descripción/finalidad no vacías. Rechazar duplicados, truncamiento, nulos (incluido el centinela), precios no positivos y valores no finitos. Informar campo o fila y causa. Derivar retornos desde la segunda rueda y mantener el identificador de rueda de cierre. Los parámetros del generador, semilla e índice se usan como metadatos, nunca como predictores.

### Reproducibilidad

Guardar junto al LAS un manifiesto de procedencia con configuración completa del generador, versiones, semilla y SHA-256 de los bytes finales. El núcleo calcula su propia huella al abrir el archivo. El manifiesto es evidencia auxiliar y el lector debe aceptar un LAS válido entregado solo. Con la misma configuración y entorno, la generación produce idénticos bytes. Mantener marcas de tiempo de ejecución fuera del LAS.

