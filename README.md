# Robo-advisor Monte Carlo (Flujo LAS 2.0 en dos pasos)

Experimento reproducible en dos comandos sobre trayectorias sintéticas multiactivo en formato LAS 2.0 financiero v1.

## Instalación reproducible

Con un entorno Python `>=3.12,<3.14` (por ejemplo `.venv` en la raíz del proyecto), instalar las dependencias fijadas y el paquete en un único comando:

```powershell
.\.venv\python.exe -m pip install -r requirements.txt -e .
```

## Ejecución en dos pasos

1. **Generar el archivo LAS sintético** (15 activos, 1.261 cierres, semilla 42):

```powershell
.\.venv\python.exe -m roboadvisor generar --config configs/base.json --salida datos/mercado.las
```

2. **Entrenar, validar y evaluar fuera de muestra desde un proceso independiente** (sin importar el generador, leyendo solo el `.las`):

```powershell
.\.venv\python.exe -m roboadvisor entrenar-validar --entrada datos/mercado.las --config configs/base.json --salida corridas/base
```

## Verificación y harness

- Pruebas rápidas (análisis estático `ruff` + suite `pytest` de contrato, matemática, restricciones, costos, temporalidad y e2e):

```powershell
.\.venv\python.exe scripts\verificar.py --modo rapidas
```

- Verificación completa (pruebas rápidas + corrida de referencia aislada en directorio temporal):

```powershell
.\.venv\python.exe scripts\verificar.py --modo todo
```

## Notebook interactiva con prints y gráficos

Podés abrir y ejecutar [notebooks/roboadvisor_simulacion_y_resultados.ipynb](notebooks/roboadvisor_simulacion_y_resultados.ipynb) usando el intérprete de `.venv` como kernel para ver paso a paso las impresiones de resultados y los gráficos de:
1. Precios sintéticos y cortes temporales.
2. Curva de riqueza fuera de muestra (`1009-1260`) y pesos finales frente a `1/N`.
3. *Fan chart* e histograma de las 1.000 trayectorias Monte Carlo a 252 ruedas.

