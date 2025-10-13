import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import f1_score, recall_score, precision_score, accuracy_score
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from keras.models import Sequential
from keras.layers import Dense
from keras.utils import to_categorical
import random
from mda_pca_function import pca, mda 

# -------------------- Data Splitting -------------------- #
def split_data(input_file, test_size):
    df = pd.read_csv(input_file)

    # Last column = labels
    label = df.iloc[:, -1]
    print("[INFO] Label distribution:\n", label.value_counts())

    # Drop labels from features
    df = df.iloc[:, :-1]

    X_train, X_test, y_train, y_test = train_test_split(
        df, label, stratify=label, test_size=test_size, random_state=42
    )

    train_combined = pd.concat([X_train, y_train], axis=1)
    return train_combined, X_train, X_test, y_train, y_test


# -------------------- Feature Extraction -------------------- #
def extractiing_components(train_data, x_train, n_pca_components):
    print("[INFO] Performing MDA...")
    mda_components = mda(train_data.iloc[:, 0:], train_data.iloc[:, -1].nunique())
    print("[INFO] MDA components shape:", mda_components.shape)

    print("[INFO] Performing PCA...")
    sorted_eigen_vec, varience = pca(x_train.iloc[:, 1:2001])

    # Plot PCA explained variance
    plt.figure(figsize=(12, 6))
    cum_sum_exp = np.cumsum(varience[:150])
    plt.bar(
        range(0, len(varience[:150])),
        varience[:150],
        alpha=0.5,
        align='center',
        label='Individual explained variance'
    )
    plt.ylabel('Explained variance ratio')
    plt.xlabel('Principal component index')
    plt.legend(loc='best')
    plt.tight_layout()
    os.makedirs("plots", exist_ok=True)
    plt.savefig("plots/pca_variance_plot.png")
    plt.close()

    # Top N PCA components
    pca_components = sorted_eigen_vec[:, 0:n_pca_components]

    # Combine MDA + PCA
    combined_components = np.concatenate((mda_components, pca_components), axis=1)
    print("[INFO] Total components shape:", combined_components.shape)

    return combined_components


# -------------------- Transform Data -------------------- #
def transforming_data(X_train, X_test, components):
    print("[INFO] Projecting data using learned components...")
    transformed_train = np.dot(X_train.iloc[:, 1:], components)
    transformed_test = np.dot(X_test.iloc[:, 1:], components)

    train_projections = pd.DataFrame(transformed_train.real)
    test_projections = pd.DataFrame(transformed_test.real)

    os.makedirs("projected_data", exist_ok=True)
    train_projections.to_csv("projected_data/train_transformed_data.csv", index=False)
    test_projections.to_csv("projected_data/test_transformed_data.csv", index=False)

    return train_projections, test_projections


# -------------------- Neural Network Training -------------------- #
def classifier_k_fold(transformed_data, labels, k=5):
    np.random.seed(40)
    random.seed(40)

    input_shape = transformed_data.shape[1]
    num_classes = len(np.unique(labels))

    skf = StratifiedKFold(n_splits=k)

    accuracy_scores, f1_scores, recall_scores, precision_scores = [], [], [], []

    fold_num = 1
    for train_index, test_index in skf.split(transformed_data, labels):
        print(f"\n--- Fold {fold_num} ---")
        X_train, X_test = transformed_data[train_index], transformed_data[test_index]
        y_train, y_test = labels[train_index], labels[test_index]

        one_hot_labels = to_categorical(y_train, num_classes=num_classes)

        model = Sequential([
            Dense(100, activation='relu', input_shape=(input_shape,)),
            Dense(55, activation='relu'),
            Dense(30, activation='relu'),
            Dense(55, activation='relu'),
            Dense(100, activation='relu'),
            Dense(num_classes, activation='softmax')
        ])

        model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

        history = model.fit(
            X_train, one_hot_labels, epochs=20, validation_split=0.2, verbose=0, shuffle=False
        )

        # Plot loss curves
        training_loss = history.history['loss']
        validation_loss = history.history['val_loss']
        epochs = range(1, len(training_loss) + 1)
        plt.figure(figsize=(8, 6))
        plt.plot(epochs, training_loss, label='Training Loss')
        plt.plot(epochs, validation_loss, label='Validation Loss')
        plt.title(f'Training and Validation Loss - Fold {fold_num}')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.legend()
        os.makedirs("plots", exist_ok=True)
        plt.savefig(f"plots/loss_curve_fold_{fold_num}.png")
        plt.close()

        predictions = model.predict(X_test)
        predicted_labels = np.argmax(predictions, axis=1)

        acc = accuracy_score(y_test, predicted_labels)
        f_score = f1_score(y_test, predicted_labels, average='macro')
        r_score = recall_score(y_test, predicted_labels, average='macro')
        pres = precision_score(y_test, predicted_labels, average='macro')

        print(f'Accuracy: {acc:.4f} | F1: {f_score:.4f} | Recall: {r_score:.4f} | Precision: {pres:.4f}')

        accuracy_scores.append(acc)
        f1_scores.append(f_score)
        recall_scores.append(r_score)
        precision_scores.append(pres)

        fold_num += 1

    print("\n--- Cross-Validation Summary ---")
    print(f'Avg Accuracy: {np.mean(accuracy_scores):.4f}')
    print(f'Avg F1: {np.mean(f1_scores):.4f}')
    print(f'Avg Recall: {np.mean(recall_scores):.4f}')
    print(f'Avg Precision: {np.mean(precision_scores):.4f}')

    # Return the last trained model for saving
    return model


# -------------------- Main Script -------------------- #
if __name__ == "__main__":
    import argparse
    from keras.models import save_model

    parser = argparse.ArgumentParser(description="Train model with MDA+PCA and save artifacts.")
    parser.add_argument("--input_file", required=True, help="Path to processed reference CSV")
    parser.add_argument("--test_size", type=float, default=0.2, help="Test set size")
    parser.add_argument("--pca_components", type=int, default=50, help="Number of PCA components")
    args = parser.parse_args()

    # Train pipeline
    train_data, X_train, X_test, y_train, y_test = split_data(args.input_file, args.test_size)
    components = extractiing_components(train_data, X_train, args.pca_components)
    train_transformed_data, test_transformed_data = transforming_data(X_train, X_test, components)

    # Train NN model
    model = classifier_k_fold(train_transformed_data.values, y_train.values)

    # Save model + components
    os.makedirs("models", exist_ok=True)
    model.save("models/trained_model.h5")
    np.savez("models/components.npz", combined_components=components)

    # Save feature names to align query later
    feature_names = X_train.columns
    pd.Series(feature_names).to_csv("models/feature_names.csv", index=False)

    print("[INFO] Training complete. Model and components saved to 'models/'")
