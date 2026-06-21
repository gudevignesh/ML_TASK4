# ============================================================
# PRODIGY INFOTECH - Machine Learning Internship
# Task 04: Hand Gesture Recognition
# Dataset: LeapGestRecog (Kaggle)
# Platform: Google Colab
# ============================================================

# ─────────────────────────────────────────
# 1. IMPORT LIBRARIES
# ─────────────────────────────────────────
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

print("=" * 55)
print("  PRODIGY INFOTECH - ML Task 04")
print("  Hand Gesture Recognition (SVM)")
print("=" * 55)
print("\n✅ All libraries imported successfully!")

# ─────────────────────────────────────────
# 2. EXPLORE DATASET STRUCTURE
# ─────────────────────────────────────────
base_path = 'hand_gestures/leapGestRecog'

print("\n📁 Dataset Structure:")
subjects = sorted(os.listdir(base_path))
print(f"   Subjects found: {len(subjects)}")

# Get gesture classes from first subject
first_subject = os.path.join(base_path, subjects[0])
gesture_classes = sorted(os.listdir(first_subject))
print(f"   Gesture classes: {len(gesture_classes)}")
print(f"\n🖐️ Gesture Classes:")
for i, g in enumerate(gesture_classes):
    print(f"   {i:2d}. {g}")

# ─────────────────────────────────────────
# 3. LOAD & PREPROCESS IMAGES
# ─────────────────────────────────────────
IMG_SIZE  = 64    # Resize to 64x64
MAX_EACH  = 200   # 200 images per gesture class

print(f"\n🖼️ Loading images...")
print(f"   Image size     : {IMG_SIZE}x{IMG_SIZE}")
print(f"   Max per class  : {MAX_EACH}")

X = []
y = []

for subject in subjects:
    subject_path = os.path.join(base_path, subject)
    if not os.path.isdir(subject_path):
        continue

    for gesture in gesture_classes:
        gesture_path = os.path.join(subject_path, gesture)
        if not os.path.isdir(gesture_path):
            continue

        count = 0
        for filename in os.listdir(gesture_path):
            if count >= MAX_EACH:
                break
            if filename.endswith('.png') or filename.endswith('.jpg'):
                img_path = os.path.join(gesture_path, filename)
                try:
                    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                    if img is not None:
                        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                        X.append(img.flatten())
                        y.append(gesture)
                        count += 1
                except:
                    continue

X = np.array(X)
y = np.array(y)

print(f"\n✅ Images loaded successfully!")
print(f"   Total samples  : {len(X)}")
print(f"   Unique gestures: {len(np.unique(y))}")
print(f"\n📊 Samples per gesture:")
unique, counts = np.unique(y, return_counts=True)
for u, c in zip(unique, counts):
    print(f"   {u:<35}: {c}")

# ─────────────────────────────────────────
# 4. ENCODE LABELS
# ─────────────────────────────────────────
le = LabelEncoder()
y_encoded = le.fit_transform(y)
print(f"\n✅ Labels encoded!")
print(f"   Classes: {list(le.classes_)}")

# ─────────────────────────────────────────
# 5. EDA — SAMPLE IMAGES
# ─────────────────────────────────────────
gesture_names = list(le.classes_)
n_gestures    = len(gesture_names)

fig, axes = plt.subplots(2, 5, figsize=(18, 8))
fig.suptitle('Prodigy InfoTech — Task 04: Sample Hand Gesture Images',
             fontsize=14, fontweight='bold', color='#3a0ca3')

for i in range(min(10, n_gestures)):
    row = i // 5
    col = i % 5
    idx = np.where(y == gesture_names[i])[0][0]
    axes[row, col].imshow(X[idx].reshape(IMG_SIZE, IMG_SIZE), cmap='gray')
    # Clean up gesture name for display
    clean_name = gesture_names[i].split('_', 1)[-1] if '_' in gesture_names[i] else gesture_names[i]
    axes[row, col].set_title(clean_name, fontsize=9)
    axes[row, col].axis('off')

plt.tight_layout()
plt.savefig('sample_gestures.png', dpi=150, bbox_inches='tight')
plt.show()
print("\n✅ Sample gestures plot saved!")

# Class Distribution
fig2, ax = plt.subplots(figsize=(14, 6))
gesture_clean = [g.split('_', 1)[-1] if '_' in g else g for g in unique]
bars = ax.bar(gesture_clean, counts, color='#4361ee', edgecolor='white', linewidth=1.5)
ax.set_title('Prodigy InfoTech — Task 04: Gesture Class Distribution',
             fontweight='bold', color='#3a0ca3')
ax.set_xlabel('Gesture Class')
ax.set_ylabel('Number of Images')
ax.tick_params(axis='x', rotation=45)
for bar, val in zip(bars, counts):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
            str(val), ha='center', fontweight='bold', fontsize=8)
plt.tight_layout()
plt.savefig('class_distribution.png', dpi=150, bbox_inches='tight')
plt.show()
print("✅ Class distribution plot saved!")

# ─────────────────────────────────────────
# 6. NORMALIZE & SPLIT DATA
# ─────────────────────────────────────────
X_normalized = X / 255.0

X_train, X_test, y_train, y_test = train_test_split(
    X_normalized, y_encoded,
    test_size=0.2, random_state=42, stratify=y_encoded
)
print(f"\n📂 Data Split:")
print(f"   Training set : {X_train.shape[0]} images (80%)")
print(f"   Testing set  : {X_test.shape[0]} images (20%)")

# ─────────────────────────────────────────
# 7. PCA — DIMENSIONALITY REDUCTION
# ─────────────────────────────────────────
print(f"\n🔧 Applying PCA...")
n_components = 100
pca = PCA(n_components=n_components, random_state=42)
X_train_pca = pca.fit_transform(X_train)
X_test_pca  = pca.transform(X_test)
explained   = np.sum(pca.explained_variance_ratio_) * 100
print(f"   Components        : {n_components}")
print(f"   Variance explained: {explained:.2f}%")

# ─────────────────────────────────────────
# 8. FEATURE SCALING
# ─────────────────────────────────────────
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_pca)
X_test_scaled  = scaler.transform(X_test_pca)
print(f"\n✅ Feature scaling done!")

# ─────────────────────────────────────────
# 9. TRAIN SVM MODEL
# ─────────────────────────────────────────
print(f"\n🤖 Training SVM model (3-5 minutes)...")
print(f"   Kernel: RBF | C=10 | gamma=scale")
svm_model = SVC(kernel='rbf', C=10, gamma='scale', random_state=42)
svm_model.fit(X_train_scaled, y_train)
print(f"\n✅ SVM model trained successfully!")

# ─────────────────────────────────────────
# 10. PREDICTIONS & EVALUATION
# ─────────────────────────────────────────
y_pred   = svm_model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)

print("\n" + "=" * 45)
print("  📊 MODEL PERFORMANCE")
print("=" * 45)
print(f"  Accuracy : {accuracy*100:.2f}%")
print("=" * 45)
print("\n📋 Classification Report:")
print(classification_report(y_test, y_pred,
      target_names=[g.split('_',1)[-1] if '_' in g else g
                    for g in le.classes_]))

# ─────────────────────────────────────────
# 11. CONFUSION MATRIX
# ─────────────────────────────────────────
fig3, ax3 = plt.subplots(figsize=(14, 12))
cm = confusion_matrix(y_test, y_pred)
clean_labels = [g.split('_',1)[-1] if '_' in g else g for g in le.classes_]
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=clean_labels,
            yticklabels=clean_labels,
            ax=ax3)
ax3.set_title(f'Prodigy InfoTech — Task 04: Confusion Matrix\nAccuracy: {accuracy*100:.2f}%',
              fontsize=14, fontweight='bold', color='#3a0ca3')
ax3.set_xlabel('Predicted Label')
ax3.set_ylabel('True Label')
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.show()
print("\n✅ Confusion matrix saved!")

# ─────────────────────────────────────────
# 12. SAMPLE PREDICTIONS
# ─────────────────────────────────────────
fig4, axes4 = plt.subplots(2, 5, figsize=(18, 8))
fig4.suptitle('Prodigy InfoTech — Task 04: Sample Predictions',
              fontsize=14, fontweight='bold', color='#3a0ca3')

sample_indices = np.random.choice(len(X_test), 10, replace=False)

for i, idx in enumerate(sample_indices):
    row = i // 5
    col = i % 5
    axes4[row, col].imshow(X_test[idx].reshape(IMG_SIZE, IMG_SIZE), cmap='gray')
    actual    = le.classes_[y_test[idx]]
    predicted = le.classes_[y_pred[idx]]
    actual_clean    = actual.split('_',1)[-1] if '_' in actual else actual
    predicted_clean = predicted.split('_',1)[-1] if '_' in predicted else predicted
    correct = y_test[idx] == y_pred[idx]
    color   = 'green' if correct else 'red'
    axes4[row, col].set_title(f'A: {actual_clean}\nP: {predicted_clean}',
                               color=color, fontsize=8)
    axes4[row, col].axis('off')

plt.tight_layout()
plt.savefig('predictions.png', dpi=150, bbox_inches='tight')
plt.show()
print("✅ Sample predictions plot saved!")

# ─────────────────────────────────────────
# 13. DOWNLOAD OUTPUT FILES
# ─────────────────────────────────────────
from google.colab import files
print("\n📥 Downloading output files...")
files.download('sample_gestures.png')
files.download('class_distribution.png')
files.download('confusion_matrix.png')
files.download('predictions.png')

# ─────────────────────────────────────────
# 14. FINAL SUMMARY
# ─────────────────────────────────────────
print("\n" + "=" * 55)
print("  📊 FINAL SUMMARY")
print("=" * 55)
print(f"  Model          : Support Vector Machine (SVM)")
print(f"  Kernel         : RBF")
print(f"  Total Images   : {len(X)}")
print(f"  Gesture Classes: {len(le.classes_)}")
print(f"  Training Set   : {X_train.shape[0]} images")
print(f"  Testing Set    : {X_test.shape[0]} images")
print(f"  PCA Components : {n_components}")
print(f"  Accuracy       : {accuracy*100:.2f}%")
print("=" * 55)
print("\n✅ Task 04 Complete!")
print("   → sample_gestures.png")
print("   → class_distribution.png")
print("   → confusion_matrix.png")
print("   → predictions.png")
