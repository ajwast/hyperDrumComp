import pandas as pd
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

class DrumClassifier:
    def __init__(self, n_estimators=100, random_state=42):
        self.model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)

    def load_data(self, csv_path):
        df = pd.read_csv(csv_path)
        X = df.drop(columns=['label'])
        y = df['label']
        return X, y

    def train(self, X, y, test_size=0.2):
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, stratify=y, random_state=42)
        self.model.fit(X_train, y_train)

        # Evaluate
        y_pred = self.model.predict(X_test)
        print("✅ Classification Report:")
        print(classification_report(y_test, y_pred))
        print("🧩 Confusion Matrix:")
        print(confusion_matrix(y_test, y_pred))

        return X_test, y_test, y_pred

    def save_model(self, path='drum_rf_model.pkl'):
        with open(path, 'wb') as f:
            pickle.dump(self.model, f)
        print(f"💾 Model saved to: {path}")

    def load_model(self, path='drum_rf_model.pkl'):
        with open(path, 'rb') as f:
            self.model = pickle.load(f)
        print(f"📦 Model loaded from: {path}")

    def predict(self, features):
        return self.model.predict([features])

if __name__ == "__main__":
    clf = DrumClassifier()
    X, y = clf.load_data("drum_features.csv")
    clf.train(X, y)
    clf.save_model("drum_rf_model.pkl")

