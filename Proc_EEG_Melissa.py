from eeg_utils.lectura import cargar_registro, cargar_correspondencias_estimulos, extraer_eventos
from eeg_utils.spectral import crear_segmentos, calcular_psd, promediar_banda
from eeg_utils.metrics import calcular_faa, calcular_supresion
import glob
import numpy as np
import pandas as pd

archivos = glob.glob("Limpios/*.fif")
# archivos.remove('Limpios\\ch08_eeg.fif')
correspondencias = cargar_correspondencias_estimulos("correspondencias_est_Meli.pkl")

datos, sujetos = [], []
datos_sup = []

for ruta in archivos:
    raw = cargar_registro(ruta)
    events, _ = extraer_eventos(raw, n_estimulos=len(correspondencias))
    all_channels = raw.ch_names
    good_channels = [ch for ch in all_channels if ch not in raw.info['bads']]
    segmentos = crear_segmentos(raw, events, correspondencias)
    psds = calcular_psd(segmentos, n_fft=512)
    potencias = promediar_banda(psds, fmin_banda=8, fmax_banda=13,
                                good_channels=len(good_channels))
    faa = calcular_faa(potencias, raw.ch_names, good_channels)
    supresion = calcular_supresion(potencias, "LineaBase", raw.ch_names, good_channels)

    vector = np.concatenate(list(faa.values()))
    datos.append(vector)
    sujetos.append(ruta[-12:-8])

    vector_sup = np.concatenate(list(supresion.values()))
    datos_sup.append(vector_sup)

# Creo el DataFrame y lo guardo
