#Microstates for multiple participants

#Librairies
import os
import mne
from mnelab.io import read_raw
from mne_icalabel import label_components
import pyxdf
import pycrostates as pycro
#global var
data_folder = "C:\\Users\\chamery\\Desktop\\dataforTest"
session = "ses1"
channel_names = {
    "A1":"Fp1", "A2": "AF7","A3": "AF3","A4":"F1", "A5": "F3","A6":"F5","A7":"F7","A8":"FT7","A9":"FC5", "A10":"FC3","A11":"FC1",
    "A12":"C1","A13":"C3","A14":"C5","A15":"T7","A16":"TP7","A17":"CP5","A18":"CP3","A19":"CP1","A20":"P1","A21":"P3","A22":"P5",
    "A23":"P7","A24":"P9","A25":"PO7","A26":"PO3","A27":"O1","A28":"Iz","A29":"Oz","A30":"POz","A31":"Pz","A32":"CPz",
    "B1":"Fpz","B2":"Fp2","B3":"AF8","B4":"AF4","B5":"AFz","B6":"Fz","B7":"F2","B8":"F4","B9":"F6","B10":"F8","B11":"FT8",
    "B12":"FC6","B13":"FC4","B14":"FC2","B15":"FCz","B16":"Cz","B17":"C2","B18":"C4","B19":"C6","B20":"T8","B21":"TP8",
    "B22":"CP6","B23":"CP4","B24":"CP2","B25":"P2","B26":"P4","B27":"P6","B28":"P8","B29":"P10","B30":"PO8","B31":"PO4","B32":"O2"}

## FUNCTIONS
def extract_raw(fname):
    # streams ID
    streams = pyxdf.resolve_streams(fname)
    eeg_stream_id = next(s['stream_id'] for s in streams if s['type'] == 'EEG')
    marker_stream_id = next(s['stream_id'] for s in streams if s['type'] == 'Markers')

    raw = read_raw(
        fname,
        stream_ids=[eeg_stream_id],
        marker_ids=[marker_stream_id],
        prefix_markers=False,
        fs_new=None,
        gap_threshold=0.0,
    )

    raw.pick(["A1", "A2","A3", "A4","A5","A6","A7", "A8","A9","A10",
        "A11","A12","A13","A14","A15","A16","A17","A18","A19","A20",
        "A21","A22","A23","A24","A25","A26","A27","A28","A29","A30",
        "A31","A32","B1","B2","B3","B4","B5","B6","B7","B8","B9","B10",
        "B11","B12","B13","B14", "B15","B16","B17","B18","B19","B20",
        "B21","B22","B23","B24","B25","B26","B27","B28","B29","B30",
        "B31","B32"])

    raw.rename_channels(channel_names) #Channel names
    raw.set_montage("biosemi64")#Set montage
    raw.set_eeg_reference("average")   #Rereference average
    #raw.set_eeg_reference("Cz")   #Rereference average  #!!! NON ON FAIT LE REREF SUR CZ!!
    #est ce qu'il faut quand meme faire un avg reref avant? 

    return raw

def extract_task(eegdata, task_marker = "RS"):
    start_RS = eegdata.annotations.onset[eegdata.annotations.description == ["Start_"+task_marker]][0]
    end_RS = eegdata.annotations.onset[eegdata.annotations.description == ["End_"+task_marker]][0]
    rs_data = eegdata.copy().crop(tmin=start_RS, tmax=end_RS)
    return rs_data

def extract_closedEyes(eegdata, ec_marker = "RS_EC", window= [0,30]):
    #AVEC XDF : les onsets des annotations sont en temps absolu (depuis le début de l'enregistrement XDF), pas relatifs au début du signal MNE.
    first_onset = eegdata.annotations.onset[window[0]]
    start_EC = eegdata.annotations.onset[eegdata.annotations.description == ec_marker] - first_onset
    ec_data = eegdata([eegdata.copy().crop(onset, onset+window[1]) for onset in start_EC])
    return ec_data
    
def MS_preproc(eegdata):

    #Filter
    eegdata.filter(1, 40)
    #Channel interpolation
    
    #ICA
    ica = mne.preprocessing.ICA(n_components=60,
                             random_state=97, # seed for reproducibility None for default
                             method="infomax")
    ica.fit(eegdata)
    ica.plot_components()


    return eegdata

def epoching(eegdata,epoch_length=2):
    eeg_epoched = mne.make_fixed_length_epochs(eegdata, duration=epoch_length, preload=True)
    
    return eeg_epoched





####MAIN
if __name__ == "__main__":
    
    files = os.listdir(data_folder)
    participant_files = [f for f in files if os.path.isfile(data_folder+'/'+f) and session in f and 'P37' in f]
    individual_cluster_centers = list()
    print(participant_files)

    #for p_file in participant_files:
     #   fname = f"{data_folder}\\{p_file}"    
      #  print(fname)

       # raw_eeg = extract_raw(fname)
        #rs_data = extract_task(raw_eeg, task_marker = "RS")
        #ec_data = extract_closedEyes(raw_eeg, ec_marker = "RS_EC", window= [0,30])

        #preprocessing with filter, ICA and channel interpolation
        #eeg_preprocessed = MS_preproc(raw_eeg)
        #epoching 2 seconds + check epochs
        #eeg_epoched = epoching(eeg_preprocessed)
        # gfp peaks
        #eeg_gfp_peaks = pycro.preprocessing.extract_gfp_peaks(eeg_epoched)
        # subject level clustering (segmentation participant level)
        #ModK = pycro.clustering.ModKMeans(n_clusters=4, random_state=42)
        #ModK.fit(eeg_gfp_peaks, n_jobs=2)
        #individual_cluster_centers.append(ModK.cluster_centers_)
    
    