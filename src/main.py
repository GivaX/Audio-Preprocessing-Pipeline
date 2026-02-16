import librosa
import os
import soundfile as sf
import pandas as pd
import matplotlib.pyplot as plt
import whisper 

inputDir = 'data/raw/test'
outputDir = 'data/processed'
metadata_list = []

model = whisper.load_model("base")

for root, dir, files in os.walk(inputDir):
    for file in files:
        try:
            if file.endswith('.wav'):
                filePath = os.path.join(root, file)
                y, sr = librosa.load(filePath, sr = None, mono=True) # Load audio file
                print(f'Processing {file} with original sample rate {sr}')
                print(f'Original duration: {librosa.get_duration(y=y, sr=sr)} seconds')
                y = librosa.resample(y, orig_sr=sr, target_sr=16000) # Resample to 16kHz
                y_trimmed, _ = librosa.effects.trim(y, top_db=35) # Trim leading/trailing silence
                y_normal = librosa.util.normalize(y_trimmed) # Normalize audio
                outPath = os.path.join(outputDir, file)
                sf.write(outPath, y_normal, 16000)
                result = model.transcribe(y_normal) # Transcribe audio using Whisper
                metadata_list.append({'file':file, 'text':result['text'].strip(), 'duration':librosa.get_duration(y=y_normal, sr = 16000), 'sample_rate':16000})
                print(f'Processed {file}')
        except Exception as e:
            print(f'Skipping bad file {file, e}')
           

df = pd.DataFrame(metadata_list)
df.to_csv(os.path.join(outputDir, 'metadata.csv'), index=False)

