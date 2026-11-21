"""
Modelo NUEVO ST-GCN: red convolucional sobre el grafo del esqueleto (articulaciones conectadas como en el cuerpo
y en la mano, más conexiones aprendidas), con el nuevo vocabulario.

Ejecutar desde modelo/ (evaluación final con 5 semillas):
    python src2/entrenar_stgcn.py
Opciones: --semillas 1 2 3 | --sin-preentreno | --ensamble 5 | --tta | --epocas N | --lr X | --sufijo _prueba
"""
from comun import ejecutar

if __name__ == "__main__":
    ejecutar("stgcn")
