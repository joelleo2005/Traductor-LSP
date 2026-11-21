"""
ST-GCN de HUESOS: la misma red que entrenar_stgcn.py, pero la entrada de cada articulación es el vector desde su
articulación padre (dirección y largo de cada segmento del brazo y de los dedos) en lugar de su posición.

Por sí solo rinde parecido al ST-GCN de articulaciones, pero se equivoca en otras muestras: combinados en
ensamble.py (enfoque de dos flujos, como 2s-AGCN) suelen mejorar el accuracy.

Ejecutar desde modelo/:
    python src2/preentrenar.py --modelo stgcn_huesos
    python src2/entrenar_stgcn_huesos.py
"""
from comun import ejecutar

if __name__ == "__main__":
    ejecutar("stgcn_huesos")
