import librosa
import os
import soundfile as sf
import pandas as pd
import matplotlib.pyplot as plt

inputDir = 'data/raw/test'
outputDir = 'data/processed'
metadata_list = []

for root, dir, files in os.walk(inputDir):
    for file in files:
        try:
            if file.endswith('.wav'):
                filePath = os.path.join(root, file)
                y, sr = librosa.load(filePath, sr = None, mono=True)
                print(f'Processing {file} with original sample rate {sr}')
                print(f'Original duration: {librosa.get_duration(y=y, sr=sr)} seconds')
                y = librosa.resample(y, orig_sr=sr, target_sr=16000)
                y_trimmed, _ = librosa.effects.trim(y, top_db=35)
                y_normal = librosa.util.normalize(y_trimmed)
                sf.write(os.path.join(outputDir, file), y_normal, 16000)
                metadata_list.append({'file':file, 'duration':librosa.get_duration(y=y_normal, sr = 16000), 'sample_rate':16000})
                print(f'Processed {file}')
        except Exception as e:
            print(f'Skipping bad file {file, e}')
           

df = pd.DataFrame(metadata_list)
df.to_csv(os.path.join(outputDir, 'metadata.csv'), index=False)

