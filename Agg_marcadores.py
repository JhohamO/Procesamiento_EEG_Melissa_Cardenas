import pandas as pd
import numpy as np
import glob
import pybv
import scipy.io

#Leo la ruta de los archivos de affectiva y de EEG
archivos_csv = glob.glob("Affectiva_experimental\\*.csv")
archivos_mat = glob.glob("Labchart_experimental\\*.mat")

"""Sujetos a quitar en control"""
# #Solo hay registro de un canal y está vacío
# archivos_csv.remove('Affectiva_control\\001_cm14.csv')  #Es un archivo vacío
# archivos_csv.remove('Affectiva_control\\014_cm250.csv')  #Sujeto a quitar
# archivos_csv.remove('Affectiva_control\\024_cm10.csv')  #Tiene solo el marcador al final, no sé con qué tiempo se corresponde

"""Sujetos a quitar en experimental"""
archivos_csv.remove('Affectiva_experimental\\011_em12.csv') #No tengo Labchart, pero creo que se exportó mal
archivos_csv.remove('Affectiva_experimental\\014_em19.csv') #No tengo Labchart, pero dice que no hay Fp2


#Voy a recorrer a todos los sujetos
no_mat = []

for nombredoc in archivos_csv:
# #Selecciono el primer archivo para programar
# nombredoc = archivos_csv[0]

    #Leo el archivo
    documento = pd.read_csv(nombredoc, skiprows=26)

    #Guardo los únicas columnas de interes
    documento = documento[['Timestamp', 'SourceStimuliName']]

    #Estímulos de interés
    estimulos = [
        "LineaBase", "Instrucciones inicio-1", "Survey-48", "Instrucciones inicio-29", "Survey-52", "Survey-49", "Survey-44",
        "Instrucciones inicio-35", "Survey-57", "Survey-56", "Survey-53", "Survey-55", "Instrucciones inicio-2",
        "Instrucciones inicio-5", "Survey-51", "Instrucciones inicio-24", "Survey-60", "Instrucciones inicio-3", "Survey-59",
        "Instrucciones inicio-6", "Instrucciones inicio-36", "Instrucciones inicio-23", "Survey-58", "Survey-54", "Survey-50",
        "Survey-63", "Instrucciones inicio-26", "Survey-62", "Instrucciones inicio-21", "Instrucciones inicio-19",
        "Instrucciones inicio-14", "Instrucciones inicio-22", "Instrucciones inicio-11", "Instrucciones inicio-20",
        "Instrucciones inicio-30", "Survey-65", "Survey-67", "Instrucciones inicio-32", "Instrucciones inicio-38",
        "Survey-61", "Instrucciones inicio-27", "Instrucciones inicio-31", "Instrucciones inicio-10", "Instrucciones inicio-9",
        "Instrucciones inicio-37", "Instrucciones inicio-15", "Instrucciones inicio-33", "Instrucciones inicio-7",
        "Instrucciones inicio-17", "Instrucciones inicio-8", "Instrucciones inicio-39", "Instrucciones inicio-28",
        "Instrucciones inicio-13", "Instrucciones inicio-41", "Survey-64", "Instrucciones inicio-12", "Instrucciones inicio-42",
        "Instrucciones inicio-16", "Instrucciones inicio-25", "Instrucciones inicio-18", "Instrucciones inicio-40",
        "Instrucciones inicio-34",
    ]

    #Filtro el dataframe para quedarme solo con los estímulos de interés
    documento_filtrado = documento[documento["SourceStimuliName"].isin(estimulos)]

    #Creo una matriz donde voy a guardar los inicios y finales de los estímulos
    inicios_finales = np.zeros((len(estimulos), 2))

    #Extraigo el inicio y final de cada estímulo
    inicios_finales[:, 0] = documento_filtrado.drop_duplicates(subset="SourceStimuliName", keep="first")["Timestamp"].values
    inicios_finales[:, 1] = documento_filtrado.drop_duplicates(subset="SourceStimuliName", keep="last")["Timestamp"].values

    #Dejo alineado con respecto al inicio de la línea base
    inicios_finales -= inicios_finales[0, 0]

    #Busco el archivo mat correspondiente al csv
    nombre_buscar = nombredoc[-7:-4]
    buscado = next((mats for mats in archivos_mat if mats[-7:-4] == nombre_buscar), None)

    """Aquí agrego una condición cuando buscando sea None"""
    if buscado is None:
        no_mat.append(nombredoc)
        continue

    #Cargo el archivo
    archivo_mat = scipy.io.loadmat(buscado)

    #Extraigo la info del amrcador
    marcadores_mat = archivo_mat["com"]

    #Dp de inicio
    inicio_lb = marcadores_mat[0][2]

    #Como el inicio de la línea base es el primer marcador, lo sumo a los inicios y finales para que queden con respecto a ese marcador
    inicios_finales += int(inicio_lb)
    inicios_finales = inicios_finales.astype(int)

    #Extraigo la información de los canales
    nombre_canales = archivo_mat["titles"]
    canales_eeg = nombre_canales[1:]

    #Extraigo el vector de datos del registro
    datos_mat = archivo_mat["data"][0]

    #Extriago inicio y finales de los canales de EEG para fraccionar la info en canales
    inicios = archivo_mat["datastart"]
    finales = archivo_mat["dataend"]

    #Creo una lista vacía donde voy a guardar los datos de EEG
    datosEEG = []

    #Utilizo un bucle para llenar la lista
    for canal in range(len(canales_eeg)):
        if np.shape(inicios) == (9, 1):
            inicio = inicios[canal+1][0]         #Sumo 1 para saltarme el canal de GSR que está de primeras
            final = finales[canal+1][0]
            datosEEG.append(datos_mat[int(inicio):int(final)])
        elif np.shape(inicios) == (9, 2):
            inicio = inicios[canal+1][1]
            final = finales[canal+1][1]
            datosEEG.append(datos_mat[int(inicio):int(final)])
        elif np.shape(inicios) == (9, 3):
            inicio = inicios[canal+1][2]
            final = finales[canal+1][2]
            datosEEG.append(datos_mat[int(inicio):int(final)])
        else:
            raise ValueError("La forma de los inicios no es la esperada. Se esperaba (9, 1) pero se encontró {}".format(np.shape(inicios)))

    #Convierto la matriz a un array
    datosEEG = np.array(datosEEG)

    #Aplano la matriz de incios y finales para tener un vector de eventos
    eventos_tiempos = inicios_finales.flatten()

    #Creo un vector de identificadores de lso eventos de la forma [1, 1, 2, 2, 3, 3,...] para cada estímulo
    identificadores = np.repeat(np.arange(1, len(estimulos) + 1), 2)

    #Creo el vector de eventos con los tiempos y los identificadores
    eventos = np.column_stack((eventos_tiempos, identificadores))

    #Confirmo que sean enteros las entradas del vector de eventos
    eventos = eventos.astype(int)

    """Código para reordenar los canales"""
    # Defino el orden estándar de los canales EEG
    orden_estandar = ["Fp1", "Fp2", "F3", "F4", "F7", "F8", "C3", "C4"]

    # Extraigo los nombres actuales de los canales
    nombre_canales = archivo_mat["titles"][1:].flatten()
    nombre_canales = [canal.strip() for canal in nombre_canales]  # Limpia espacios en blanco

    # Encuentro los índices para reorganizar los datos
    indices_reordenados = [nombre_canales.index(canal) for canal in orden_estandar]

    # Reordeno datosEEG para que sigan el orden estándar
    datosEEG = datosEEG[indices_reordenados]

    # Actualizo el orden de los nombres de canales
    canales_eeg = [nombre_canales[i] for i in indices_reordenados]

    #Guardo el archivo eeg
    pybv.write_brainvision(data=datosEEG, sfreq=1000, ch_names=canales_eeg, fname_base=nombredoc[-7:-4],
                               folder_out="./Archivos_BrainVision_experimental", events=eventos, overwrite=True)




