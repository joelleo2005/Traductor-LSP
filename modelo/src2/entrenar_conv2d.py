"""
Modelo PROPUESTO Conv2D sobre la imagen TSSI (misma arquitectura que src/) con el nuevo vocabulario.

Ejecutar desde modelo/ (evaluación final con 5 semillas):
    python src2/entrenar_conv2d.py
Opciones: --semillas 1 2 3 | --sin-preentreno | --ensamble 5 | --tta | --epocas N | --lr X | --sufijo _prueba
"""
from comun import ejecutar

if __name__ == "__main__":
    ejecutar("conv2d")
