import numpy as np
import pandas as pd
import mne
import glob
import matplotlib

"""
ch02_eeg.fif es solo ruido (no limpié)
ch11 feo, pero lo limpié igual
ch15 re ruido, pero lo limpié igual
ch19 solo ruido
ch23 ruidoso
cm05 demasiado ruidoso, no usar
cm06 le quité muchos artefactos de parpadeos
cm07 quité Fp1 por ruidoso y la estimación del EOG se hace a partir de este canal
"""

#Tomo el backend adecuado apra hacer los ploteos de mne
matplotlib.use("Qt5Agg")

#Leo la ruta de los archivos vhdr
archivos_vhdr = glob.glob("Archivos_BrainVision\\*.vhdr")

#Selecciono el archivo que voy a limpiar
archivo_vhdr = archivos_vhdr[24]
#20 hecho
#Leo el sujeto con mne
raw = mne.io.read_raw_brainvision(archivo_vhdr, preload=True)

#Lo filtro
raw_filtered = raw.copy().filter(0.1, 30.)

#Extraigo la información de Fp1 y C3 para crear el canal de EOG
fp1_data = raw_filtered.get_data(picks='Fp1')[0]
c3_data = raw_filtered.get_data(picks='C3')[0]

#Creo el canal de EOG restando Fp1 - C3
eog_data = fp1_data - c3_data

#Creo un objeto raw array para el canal de EOG
info_nuevo = mne.create_info(['EOG'], raw_filtered.info['sfreq'], ch_types='eeg')
raw_nuevo = mne.io.RawArray(eog_data[np.newaxis, :], info_nuevo)

#Filtro este nuevo canal
raw_nuevo_filtered = raw_nuevo.copy().filter(None, 6.)

#Agrego el canal de EOG al objeto raw original
raw_filtered.add_channels([raw_nuevo_filtered], force_update_info=True)

"""Voy a crear el projector del EOG para remover los parpadeos"""
eog_projs, _ = mne.preprocessing.compute_proj_eog(raw_filtered, n_grad=0, n_mag=0, n_eeg=1, ch_name='EOG', no_proj=True)

#Agrego el proyector al objeto raw
raw_filtered.add_proj(eog_projs)
raw_clean = raw_filtered.copy().apply_proj()

#Ploteo para realizar limpieza manual
raw_clean.plot(block=True, scalings='auto')

#Quito el canal de EOG para guardar el archivo limpio
raw_clean.drop_channels(['EOG'])

#Guardo el archivo limpio
raw_clean.save(f"Limpios\\{archivo_vhdr[-9:-5]}_eeg.fif", overwrite=True)

