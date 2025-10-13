import pandas as pd
import numpy as np
from keras.models import load_model
import argparse
import os

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict labels for query data using trained model")
    parser.add_argument("--query_file", required=True, help="Path to preprocessed query CSV")
    parser.add_argument("--output_file", default="query_predictions.csv", help="Where to save predictions")
    args = parser.parse_args()

    # Load query data
    query_df = pd.read_csv(args.query_file)
    print(f"[INFO] Loaded query data shape: {query_df.shape}")

    # Load saved components
    components = np.load("models/components.npz")
    combined_components = components["combined_components"]
    print(f"[INFO] Loaded components shape: {combined_components.shape}")

    # Project query data
    projected_query = np.dot(query_df.iloc[:,1:], combined_components)
    projected_df = pd.DataFrame(projected_query.real)
    os.makedirs("projected_data", exist_ok=True)
    projected_df.to_csv("projected_data/query_transformed_data.csv", index=False)

    # Load trained model
    model = load_model("models/trained_model.h5")
    predictions = model.predict(projected_query)
    predicted_labels = np.argmax(predictions, axis=1)

    # Save predictions
    out_df = pd.DataFrame({"Cell": query_df.iloc[:,0], "Predicted_Label": predicted_labels})
    out_df.to_csv(args.output_file, index=False)
    print(f"[INFO] Predictions saved to {args.output_file}")
