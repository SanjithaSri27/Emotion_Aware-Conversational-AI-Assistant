# src/preprocess.py — Extract MFCC features from RAVDESS audio files

import os, glob
import numpy as np
import librosa

# RAVDESS emotion label map (from filename: 03 = Happy, etc.)
RAVDESS_EMOTIONS = {
    '01': 0,  # neutral
    '02': 1,  # calm
    '03': 2,  # happy
    '04': 3,  # sad
    '05': 4,  # angry
    '06': 5,  # fearful
    '07': 6,  # disgusted
    '08': 7,  # surprised
}

def extract_mfcc(audio_path, max_len=128, n_mfcc=40, sr=22050):
    """Load audio, extract MFCC, pad/truncate to fixed length."""
    y, _ = librosa.load(audio_path, sr=sr)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)  # (40, T)
    
    # Pad or truncate time axis to max_len
    if mfcc.shape[1] < max_len:
        pad_width = max_len - mfcc.shape[1]
        mfcc = np.pad(mfcc, ((0, 0), (0, pad_width)))
    else:
        mfcc = mfcc[:, :max_len]
    
    return mfcc  # shape: (40, 128)

def process_ravdess(data_dir="data/ravdess", out_dir="data/processed"):
    """Process all RAVDESS .wav files → save features.npy and labels.npy"""
    os.makedirs(out_dir, exist_ok=True)
    features, labels = [], []
    
    wav_files = glob.glob(os.path.join(data_dir, "**/*.wav"), recursive=True)
    print(f"Found {len(wav_files)} audio files")
    
    for path in wav_files:
        filename = os.path.basename(path)
        parts = filename.replace(".wav", "").split("-")
        emotion_code = parts[2]  # 3rd part = emotion
        
        if emotion_code not in RAVDESS_EMOTIONS:
            continue
        
        mfcc = extract_mfcc(path)
        features.append(mfcc)
        labels.append(RAVDESS_EMOTIONS[emotion_code])
    
    features = np.array(features)  # (N, 40, 128)
    labels = np.array(labels)      # (N,)
    
    np.save(os.path.join(out_dir, "features.npy"), features)
    np.save(os.path.join(out_dir, "labels.npy"), labels)
    print(f"Saved: features {features.shape}, labels {labels.shape}")

if __name__ == "__main__":
    process_ravdess()