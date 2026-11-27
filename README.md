# Detector biométrico anti-suplantación facial

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green.svg)](https://opencv.org/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-FaceMesh-orange.svg)](https://developers.google.com/mediapipe)

Autor: Gustavo Bryan López Cosme (FIIS UNI | LabIAR)

Sistema en Python y OpenCV para distinguir un rostro real frente a cámara de un intento de suplantación con foto impresa o video en pantalla. Lo armé combinando geometría facial con MediaPipe FaceMesh y análisis de nitidez de textura en CPU sin depender de GPU.

## Cómo funciona

El flujo procesa cada cuadro de video en dos pasos:

1. **Malla facial y prueba de parpadeo (EAR):** MediaPipe FaceMesh ubica 468 puntos del rostro. Con los puntos de los ojos calculo el Eye Aspect Ratio (EAR) cuadro a cuadro para verificar parpadeo real y descartar fotografías fijas:

   $$EAR = \frac{||p_2 - p_6|| + ||p_3 - p_5||}{2 \times ||p_1 - p_4||}$$

2. **Análisis de textura por filtro Laplaciano:** Calculo la varianza del Laplaciano sobre el recorte facial para detectar pérdida de nitidez y patrones Moiré típicos de grabaciones mostradas en pantallas de celular o tablet.

## Métricas medidas

En pruebas con iluminación controlada sobre CPU de gama media:

* F1-Score: 96.2%
* Velocidad de procesamiento: más de 30 FPS
* Latencia por cuadro: menos de 35 ms

## Instalación y ejecución

```bash
git clone https://github.com/Gus7Ghost/face-antispoofing-ia.git
cd face-antispoofing-ia
pip install -r requirements.txt
python anti_spoofing.py
```
