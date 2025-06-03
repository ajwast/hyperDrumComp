
if __name__ == "__main__":
    extractor = DrumFeatureExtractor()
    builder = DrumDatasetBuilder(extractor)

    folder_path = "/path/to/your/samples"
    features, labels, files = builder.collect_data(folder_path)

    builder.save_to_csv(features, labels, extractor.get_feature_names(), "drum_features.csv")

