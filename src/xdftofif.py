
## -- Libaries --
import mne
from mnelab.io import read_raw
import os
import pyxdf
import glob
import re


## -- Channels --
channel_names = {
    "A1":       "Fp1",
    "A2":       "AF7",
    "A3":       "AF3",
    "A4":       "F1",
    "A5":       "F3",
    "A6":       "F5",
    "A7":       "F7",
    "A8":       "FT7",
    "A9":      "FC5",
    "A10":      "FC3",
    "A11":      "FC1",
    "A12":      "C1",
    "A13":      "C3",
    "A14":      "C5",
    "A15":      "T7",
    "A16":      "TP7",
    "A17":      "CP5",
    "A18":      "CP3",
    "A19":      "CP1",
    "A20":      "P1",
    "A21":      "P3",
    "A22":      "P5",
    "A23":      "P7",
    "A24":      "P9",
    "A25":      "PO7",
    "A26":      "PO3",
    "A27":      "O1",
    "A28":      "Iz",
    "A29":      "Oz",
    "A30":      "POz",
    "A31":      "Pz",
    "A32":      "CPz",
    "B1":       "Fpz",
    "B2":       "Fp2",
    "B3":       "AF8",
    "B4":       "AF4",
    "B5":       "AFz",
    "B6":       "Fz",
    "B7":       "F2",
    "B8":       "F4",
    "B9":       "F6",
    "B10":      "F8",
    "B11":      "FT8",
    "B12":      "FC6",
    "B13":      "FC4",
    "B14":      "FC2",
    "B15":      "FCz",
    "B16":      "Cz",
    "B17":      "C2",
    "B18":      "C4",
    "B19":      "C6",
    "B20":      "T8",
    "B21":      "TP8",
    "B22":      "CP6",
    "B23":      "CP4",
    "B24":      "CP2",
    "B25":      "P2",
    "B26":      "P4",
    "B27":      "P6",
    "B28":      "P8",
    "B29":      "P10",
    "B30":      "PO8",
    "B31":      "PO4",
    "B32":      "O2"}
pick_list = [    "A1",
             
        "A2",
        "A3",
        "A4",
        "A5",
        "A6",
        "A7",
        "A8",
        "A9",
        "A10",
        "A11",
        "A12",
        "A13",
        "A14",
        "A15",
        "A16",
        "A17",
        "A18",
        "A19",
        "A20",
        "A21",
        "A22",
        "A23",
        "A24",
        "A25",
        "A26",
        "A27",
        "A28",
        "A29",
        "A30",
        "A31",
        "A32",
        "B1",
        "B2",
        "B3",
        "B4",
        "B5",
        "B6",
        "B7",
        "B8",
        "B9",
        "B10",
        "B11",
        "B12",
        "B13",
        "B14",
        "B15",
        "B16",
        "B17",
        "B18",
        "B19",
        "B20",
        "B21",
        "B22",
        "B23",
        "B24",
        "B25",
        "B26",
        "B27",
        "B28",
        "B29",
        "B30",
        "B31",
        "B32",
    ]

## -- Data Folders --

folder = "E:\\EXP2-LEEEGEF\\"
outputfolder = "C:\\Users\\chamery\\Documents\\EEG\\CRM_EEG\\data\\"

## -- Functions -- 
def read_xdf_file(fname):
    streams = pyxdf.resolve_streams(fname)
    eeg_stream_id = next(s['stream_id'] for s in streams if s['type'] == 'EEG')
    marker_stream_id = next(s['stream_id'] for s in streams if s['type'] == 'Markers')
    raw = read_raw(fname,
                   stream_ids=[eeg_stream_id],
                   marker_ids=[marker_stream_id],
                   prefix_markers=False,
                   fs_new=None,
                   gap_threshold=0.0,
                   preload=True)
    raw.pick(pick_list)      
    #Rename channels
    raw.rename_channels(channel_names)
    #Set montage
    raw.set_montage("biosemi64")
    return raw  

def extract_events(raw,event):
    start_event = raw.annotations.onset[raw.annotations.description == f"Start{event}"][0]
    end_event = raw.annotations.onset[raw.annotations.description == f"End{event}"][0]
    data = raw.crop(tmin=start_event, tmax=end_event)
    return(data)


## -- Main --
if __name__ == "__main__":
    
    xdf_files = glob.glob(os.path.join(folder, '**', '*.xdf'), recursive=True) # tous les fichiers xdf du dossier
    print(xdf_files)
    xdf_files = xdf_files[:2]  # on réduit le nombre de fichiers pour tester

    for xdf in xdf_files:
        ID = re.search(r'eeg\\subS(.*?)_sess', xdf).group(1)
        raw = read_xdf_file(xdf)
        # Split events CRM and RS
        raw_CRM = extract_events(raw.copy(),"CRM")
        raw_RS = extract_events(raw.copy(),"_RS")
        # Save as fif file
        outputfolder_p = os.path.join(outputfolder, f"S{ID}")
        os.makedirs(outputfolder_p, exist_ok=True)
        raw_CRM.save(os.path.join(outputfolder_p, f"S{ID}_CRM_raw.fif"), overwrite=True)
        raw_RS.save(os.path.join(outputfolder_p, f"S{ID}_RS_raw.fif"), overwrite=True)   