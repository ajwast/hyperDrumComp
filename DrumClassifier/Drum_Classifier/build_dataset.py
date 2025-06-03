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


class SyntheticMixer:
    def __init__(self, file_dict, sample_rate=22050, max_mix=3, extractor=None):
        """
        file_dict: dict with keys = labels (e.g. 'kick') and values = list of paths to audio files.
        extractor: instance of DrumFeatureExtractor or similar.
        """
        self.file_dict = file_dict
        self.sample_rate = sample_rate
        self.max_mix = max_mix
        self.extractor = extractor or DrumFeatureExtractor(sample_rate=sample_rate)
        self.labels = list(file_dict.keys())
        self.mlb = MultiLabelBinarizer(classes=self.labels)

    def mix_samples(self):
        selected_labels = random.sample(self.labels, k=random.randint(2, self.max_mix))
        signals = []

        for label in selected_labels:
            path = random.choice(self.file_dict[label])
            y, _ = librosa.load(path, sr=self.sample_rate)
            signals.append(y)

        # Pad signals to the same length
        max_len = max(len(s) for s in signals)
        padded = [np.pad(s, (0, max_len - len(s))) for s in signals]

        # Mix and normalize
        mix = np.sum(padded, axis=0)
        mix /= np.max(np.abs(mix)) + 1e-9  # normalize to avoid clipping

        return mix, selected_labels

    def generate_dataset(self, n_samples=500):
        feature_list = []
        label_list = []

        for _ in range(n_samples):
            mix, labels = self.mix_samples()
            features = self.extractor.extract_features(mix)
            feature_list.append(features)
            label_list.append(labels)

        X = pd.DataFrame(feature_list)
        Y = pd.DataFrame(self.mlb.fit_transform(label_list), columns=self.mlb.classes_)
        dataset = pd.concat([X, Y], axis=1)
        return dataset
