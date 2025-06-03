import librosa
import numpy as np

class DrumFeatureExtractor:
    def __init__(self, sr=22050, hop_length=512, n_mfcc=13):
        self.sr = sr
        self.hop_length = hop_length
        self.n_mfcc = n_mfcc

    def _aggregate_feature(self, feature):
        """Aggregate a time-series feature into mean, std, and max."""
        return np.array([
            np.mean(feature),
            np.std(feature),
            np.max(feature)
        ])

    def extract_features(self, file_path):
        y, sr = librosa.load(file_path, sr=self.sr)

        # === Spectral features ===
        spec_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
        spec_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
        spec_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
        spec_flatness = librosa.feature.spectral_flatness(y=y)

        # === ZCR and RMS ===
        zcr = librosa.feature.zero_crossing_rate(y)
        rms = librosa.feature.rms(y=y)

        # === MFCCs ===
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=self.n_mfcc)
        mfcc_features = np.hstack([
            self._aggregate_feature(mfccs[i]) for i in range(self.n_mfcc)
        ])

        # === Attack time and duration ===
        onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=self.hop_length)
        onsets = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr, hop_length=self.hop_length)

        if len(onsets) > 0:
            attack_time = librosa.frames_to_time(onsets[0], sr=sr, hop_length=self.hop_length)
        else:
            attack_time = 0.0

        duration = librosa.get_duration(y=y, sr=sr)

        # === Combine all features ===
        features = np.hstack([
            self._aggregate_feature(spec_centroid),
            self._aggregate_feature(spec_bandwidth),
            self._aggregate_feature(spec_rolloff),
            self._aggregate_feature(spec_flatness),
            self._aggregate_feature(zcr),
            self._aggregate_feature(rms),
            mfcc_features,
            np.array([attack_time, duration])
        ])

        return features

    def get_feature_names(self):
        base_stats = ['mean', 'std', 'max']

        names = (
            [f'spectral_centroid_{s}' for s in base_stats] +
            [f'spectral_bandwidth_{s}' for s in base_stats] +
            [f'spectral_rolloff_{s}' for s in base_stats] +
            [f'spectral_flatness_{s}' for s in base_stats] +
            [f'zcr_{s}' for s in base_stats] +
            [f'rms_{s}' for s in base_stats]
        )

        # Add MFCC feature names
        mfcc_names = [f'mfcc_{i}_{s}' for i in range(self.n_mfcc) for s in base_stats]
        names.extend(mfcc_names)

        # Add static feature names
        names.extend(['attack_time', 'duration'])

        return names

