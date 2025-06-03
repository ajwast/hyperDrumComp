import pandas as pd
import pickle
import matplotlib.pyplot as plt

def load_model(path='drum_rf_model.pkl'):
    with open(path, 'rb') as f:
        model = pickle.load(f)
    print(f"📦 Model loaded from: {path}")
    return model

def load_features(csv_path):
    df = pd.read_csv(csv_path)
    X = df.drop(columns=['label'])  # drop target column
    return X

def plot_feature_importances(model, X):
    importances = model.feature_importances_
    feature_names = X.columns

    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values(by='importance', ascending=False)

    print("\n🎯 Top Features:")
    print(importance_df.head(10))

    # Plot
    plt.figure(figsize=(10, 6))
    plt.barh(importance_df['feature'], importance_df['importance'])
    plt.gca().invert_yaxis()
    plt.title('Feature Importances (Random Forest)')
    plt.xlabel('Importance')
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    model_path = "drum_rf_model.pkl"
    csv_path = "drum_features.csv"

    model = load_model(model_path)
    X = load_features(csv_path)

    plot_feature_importances(model, X)

