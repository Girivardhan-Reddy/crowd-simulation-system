import os
import sys
import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler

# -----------------------------
# PATH RESOLUTION
# -----------------------------
# Get absolute path of this file
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
# Go up one level to shop directory
SHOP_DIR = os.path.dirname(CURRENT_DIR)
# Define absolute paths
DATA_PATH = os.path.join(SHOP_DIR, "data", "congestion_data.csv")
ML_DIR = CURRENT_DIR  # ml directory is where this file is

# Create ml directory if it doesn't exist
os.makedirs(ML_DIR, exist_ok=True)

# -----------------------------
# DATASET LOADING
# -----------------------------
if not os.path.exists(DATA_PATH):
    print(f"ERROR: Dataset not found at {DATA_PATH}")
    print("Please run ml/dataset.py first to generate the dataset")
    sys.exit(1)

print(f"Loading dataset from: {DATA_PATH}")
df = pd.read_csv(DATA_PATH)
print(f"Dataset loaded with shape: {df.shape}")
print(f"Classes distribution:\n{df['congestion'].value_counts()}")

# Prepare features and target
X = df.drop("congestion", axis=1)
y = df["congestion"]

# Split data with stratification to maintain class distribution
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTraining set shape: {X_train.shape}")
print(f"Test set shape: {X_test.shape}")
print(f"Training class distribution:\n{y_train.value_counts()}")
print(f"Test class distribution:\n{y_test.value_counts()}")

# Scale features for Logistic Regression (tree-based models don't need scaling)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Initialize models
models = {
    "Logistic Regression": LogisticRegression(
        random_state=42,
        max_iter=1000,
        class_weight='balanced'
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight='balanced',
        n_jobs=-1
    ),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=100,
        random_state=42,
        learning_rate=0.1,
        max_depth=3
    )
}

# Train and evaluate models
results = {}
best_model_name = None
best_accuracy = 0
best_model = None

print("\n" + "="*60)
print("MODEL TRAINING AND EVALUATION")
print("="*60)

for name, model in models.items():
    print(f"\nTraining {name}...")
    
    # Use scaled data for Logistic Regression
    if name == "Logistic Regression":
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    results[name] = {
        'model': model,
        'accuracy': accuracy,
        'predictions': y_pred
    }
    
    print(f"Accuracy: {accuracy:.4f}")
    print("Classification Report:")
    print(classification_report(y_test, y_pred))
    
    # Track best model
    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model_name = name
        best_model = model
    
    # Generate and save confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=sorted(y.unique()), 
                yticklabels=sorted(y.unique()))
    plt.title(f'Confusion Matrix - {name}\nAccuracy: {accuracy:.4f}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    
    # Save confusion matrix image with absolute path
    cm_filename = os.path.join(ML_DIR, f"confusion_matrix_{name.lower().replace(' ', '_')}.png")
    plt.savefig(cm_filename, dpi=300, bbox_inches='tight')
    print(f"Confusion matrix saved to: {cm_filename}")
    plt.close()

# Print comparison of all models
print("\n" + "="*60)
print("MODEL COMPARISON")
print("="*60)

for name, result in results.items():
    print(f"{name}: Accuracy = {result['accuracy']:.4f}")

print(f"\nBest model: {best_model_name} with accuracy = {best_accuracy:.4f}")

# Save the best model
MODEL_PATH = os.path.join(ML_DIR, "congestion_model.pkl")
if best_model_name == "Logistic Regression":
    # For Logistic Regression, we need to save both the model and the scaler
    model_data = {
        'model': best_model,
        'scaler': scaler,
        'model_type': 'Logistic Regression'
    }
    joblib.dump(model_data, MODEL_PATH)
else:
    joblib.dump(best_model, MODEL_PATH)

# Save metadata about the training
metadata = {
    'best_model': best_model_name,
    'best_accuracy': best_accuracy,
    'all_results': {k: v['accuracy'] for k, v in results.items()},
    'training_date': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
    'dataset_shape': df.shape,
    'feature_names': X.columns.tolist(),
    'class_distribution': df['congestion'].value_counts().to_dict(),
    'model_path': MODEL_PATH,
    'data_path': DATA_PATH
}

METADATA_PATH = os.path.join(ML_DIR, "training_metadata.pkl")
joblib.dump(metadata, METADATA_PATH)

print(f"\nBest model ({best_model_name}) saved to: {MODEL_PATH}")
print(f"Training metadata saved to: {METADATA_PATH}")

# Feature importance for tree-based models
if best_model_name in ["Random Forest", "Gradient Boosting"]:
    print(f"\nFeature Importance from {best_model_name}:")
    importances = best_model.feature_importances_
    feature_importance_df = pd.DataFrame({
        'Feature': X.columns,
        'Importance': importances
    }).sort_values('Importance', ascending=False)
    
    print(feature_importance_df.to_string(index=False))
    
    # Plot feature importance
    plt.figure(figsize=(10, 6))
    sns.barplot(data=feature_importance_df, x='Importance', y='Feature', palette='viridis')
    plt.title(f'Feature Importance - {best_model_name}')
    plt.tight_layout()
    
    feature_importance_path = os.path.join(ML_DIR, f"feature_importance_{best_model_name.lower().replace(' ', '_')}.png")
    plt.savefig(feature_importance_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Feature importance plot saved to: {feature_importance_path}")

print("\n" + "="*60)
print("TRAINING COMPLETED SUCCESSFULLY")
print("="*60)