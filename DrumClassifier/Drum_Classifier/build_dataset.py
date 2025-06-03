import os
import librosa
import numpy as np
import pandas as pd
from drum_feature_extractor import DrumFeatureExtractor

class DrumDatasetBuilder:
    def __init__(self, extractor: DrumFeatureExtractor):
        self.extractor = extractor

        # Keywords to label mapping (case-insensitive)
        self.label_map = {
            'kick': 'kick',
            'bass drum': 'kick',
            'snare': 'snare',
            'clap': 'clap',
            'hat': 'hi-hat'
        }

    def infer_label(self, filename: str):
        fname = filename.lower()
        for keyword, label in self.label_map.items():
            if keyword in fname:
                return label
        return None  # Unknown or ignored

    def collect_data(self, folder: str):
        features = []
        labels = []
        file_paths = []

        for root, _, files in os.walk(folder):
            for file in files:
                if file.lower().endswith('.wav'):
                    label = self.infer_label(file)
                    if label is None:
                        continue  # skip unknown labels
                    try:
                        path = os.path.join(root, file)
                        feats = self.extractor.extract_features(path)
                        features.append(feats)
                        labels.append(label)
                        file_paths.append(path)
                    except Exception as e:
                        print(f"⚠️ Error processing {file}: {e}")

        return np.array(features), np.array(labels), file_paths

    def save_to_csv(self, features, labels, feature_names, output_path="drum_features.csv"):
        df = pd.DataFrame(features, columns=feature_names)
        df['label'] = labels
        df.to_csv(output_path, index=False)
        print(f"✅ Saved dataset to {output_path}")

