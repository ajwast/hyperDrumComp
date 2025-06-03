if __name__ == "__main__":
    clf = DrumClassifier()
    X, y = clf.load_data("drum_features.csv")
    clf.train(X, y)
    clf.save_model("drum_rf_model.pkl")

