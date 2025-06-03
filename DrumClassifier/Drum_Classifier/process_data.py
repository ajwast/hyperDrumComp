from drum_feature_extractor import DrumFeatureExtractor
from build_dataset import DrumDatasetBuilder

if __name__ == "__main__":
    extractor = DrumFeatureExtractor()
    builder = DrumDatasetBuilder(extractor)

    folder_path = "./Drums"
    features, labels, files = builder.collect_data(folder_path)

    builder.save_to_csv(features, labels, extractor.get_feature_names(), "drum_features.csv")

