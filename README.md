# Mapa Delictivo CDMX

Este proyecto analiza la incidencia delictiva en la Ciudad de México utilizando:
- Estimación de densidad por núcleos (KDE 1D y 2D, base y adaptativo)
- Modelos temporales (Regresión Lineal y SVR)
- Visualizaciones interactivas mediante un menú en consola

El programa principal permite explorar los datos por alcaldía, tipo de delito
y tiempo, generando gráficas comparativas y modelos de tendencia.

## Requisitos

Instalar dependencias:

```bash
pip install -r requirements.txt
```

## Uso

Ejecutar el archivo principal:

```bash
python MapaDelictivo.py
```

Se abrirá un menú interactivo junto con las instrucciones donde puedes:

- Generar KDE 1D y 2D
- Comparar estimadores base vs adaptativo
- Analizar tendencias temporales
- Visualizar resultados por alcaldía o tipo de delito

## Datos

Los datos provienen de la Fiscalía General de Justicia de la CDMX:
https://www.fgjcdmx.gob.mx/procuraduria/estadisticas-delictivas

Incluyen:

- Conteo mensual de delitos
- 16 alcaldías
- 7 categorías delictivas
- Periodo 2022–2025

## Archivos principales

- MapaDelictivo.py — Programa interactivo del proyecto
- incidencia_cdmx_2022_2025.csv — Dataset procesado
- Proyecto.ipynb — Notebook con el análisis exploratorio
- Reporte_MapaDelictivoCDMX.pdf — Reporte final del proyecto
- requirements.txt — Dependencias del entorno