import os
import numpy as np
import tensorflow as tf
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    roc_curve,
    auc,
    classification_report,
)
import matplotlib.pyplot as plt
import seaborn as sns


# 1. Load data
range_doppler_features = np.load("data/npz_files/radar-motor.npz", allow_pickle=True)
x_data, y_data = range_doppler_features['out_x'], range_doppler_features['out_y']

# Get class count and names (sorted)
classes_values = sorted(os.listdir("data/radar-motor"))
num_classes = len(classes_values)
print("Classes:", classes_values)

# Zero-indexed integer labels (assuming original labels start from 1)
y_data_int = (y_data - 1).astype(int)

# 2. Prepare sequences of 4 frames
sequence_length = 4
x_sequences = []
y_sequences_int = []

for i in range(len(x_data) - sequence_length + 1):
    x_sequences.append(x_data[i : i + sequence_length])
    y_sequences_int.append(y_data_int[i + sequence_length - 1])  # Label from last frame

x_sequences = np.array(x_sequences)  # (samples, 4, 16, 128)
x_sequences = np.expand_dims(x_sequences, axis=-1)  # (samples, 4, 16, 128, 1)
y_sequences_int = np.array(y_sequences_int)
y_sequences_onehot = tf.keras.utils.to_categorical(y_sequences_int, num_classes)


# --- Squeeze-and-Excitation Block ---
def se_block(input_tensor, reduction=16):
    channels = input_tensor.shape[-1]
    se = tf.keras.layers.GlobalAveragePooling2D()(input_tensor)
    se = tf.keras.layers.Dense(channels // reduction, activation='relu')(se)
    se = tf.keras.layers.Dense(channels, activation='sigmoid')(se)
    se = tf.keras.layers.Reshape((1, 1, channels))(se)
    return tf.keras.layers.Multiply()([input_tensor, se])


# --- Shared CNN Feature Extractor ---
def create_shared_cnn():
    input_layer = tf.keras.Input(shape=(16, 128, 1))
    x = tf.keras.layers.Conv2D(32, (3, 3), padding='same', activation='relu')(input_layer)
    x = tf.keras.layers.BatchNormalization()(x)
    x = se_block(x)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x)

    x = tf.keras.layers.Conv2D(64, (3, 3), padding='same', activation='relu')(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = se_block(x)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x)

    x = tf.keras.layers.Conv2D(128, (3, 3), padding='same', activation='relu')(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = se_block(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)

    return tf.keras.models.Model(input_layer, x, name="shared_cnn")


# --- Temporal Attention Layer ---
class TemporalAttention(tf.keras.layers.Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def build(self, input_shape):
        feature_dim = input_shape[-1]
        self.q_dense = tf.keras.layers.Dense(feature_dim)
        self.k_dense = tf.keras.layers.Dense(feature_dim)
        self.v_dense = tf.keras.layers.Dense(feature_dim)

    def call(self, x):
        q = self.q_dense(x)
        k = self.k_dense(x)
        v = self.v_dense(x)

        score = tf.matmul(q, k, transpose_b=True)
        score /= tf.math.sqrt(tf.cast(tf.shape(k)[-1], tf.float32))
        weights = tf.nn.softmax(score, axis=-1)
        return tf.matmul(weights, v)


# --- Model Assembly ---
def build_temporal_attention_model():
    shared_cnn = create_shared_cnn()

    input_sequence = tf.keras.Input(shape=(4, 16, 128, 1))
    features = tf.keras.layers.TimeDistributed(shared_cnn)(input_sequence)

    attention_features = TemporalAttention()(features)
    pooled = tf.keras.layers.GlobalAveragePooling1D()(attention_features)

    x = tf.keras.layers.Dense(128, activation='relu')(pooled)
    x = tf.keras.layers.Dropout(0.5)(x)
    output = tf.keras.layers.Dense(num_classes, activation='softmax')(x)

    return tf.keras.models.Model(inputs=input_sequence, outputs=output)


# 3. 5-Fold Stratified Cross-Validation
N_SPLITS = 5
BATCH_SIZE = 5
EPOCHS = 200

skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)

fold_accuracies = []
all_y_true_int = []
all_y_true_onehot = []
all_y_pred_probs = []

for fold, (train_idx, val_idx) in enumerate(skf.split(x_sequences, y_sequences_int), start=1):
    print(f"\n{'='*20} Fold {fold}/{N_SPLITS} {'='*20}")

    # Clear previous model from memory to prevent weight/graph leakage
    tf.keras.backend.clear_session()

    x_train, x_val = x_sequences[train_idx], x_sequences[val_idx]
    y_train, y_val = y_sequences_onehot[train_idx], y_sequences_onehot[val_idx]

    train_dataset = tf.data.Dataset.from_tensor_slices((x_train, y_train)).batch(BATCH_SIZE)
    val_dataset = tf.data.Dataset.from_tensor_slices((x_val, y_val)).batch(BATCH_SIZE)

    model = build_temporal_attention_model()
    model.compile(
        loss=tf.keras.losses.CategoricalCrossentropy(),
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-6),
        metrics=['accuracy'],
    )

    checkpoint_path = f"saved-model/best-radar-motor-fault-fold-{fold}.keras"
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss', patience=5, restore_best_weights=True
    )
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        checkpoint_path, monitor="val_loss", save_best_only=True, verbose=0
    )

    model.fit(
        train_dataset,
        epochs=EPOCHS,
        validation_data=val_dataset,
        callbacks=[early_stopping, checkpoint],
        verbose=1,
    )

    # Load best weights for this fold and predict on validation split
    best_model = tf.keras.models.load_model(
        checkpoint_path, custom_objects={'TemporalAttention': TemporalAttention}
    )
    val_probs = best_model.predict(val_dataset, verbose=0)
    val_preds = np.argmax(val_probs, axis=1)
    val_true = y_sequences_int[val_idx]

    fold_acc = accuracy_score(val_true, val_preds)
    fold_accuracies.append(fold_acc)
    print(f"Fold {fold} Accuracy: {fold_acc:.4f}")

    # Store out-of-fold predictions for overall evaluation
    all_y_true_int.extend(val_true)
    all_y_true_onehot.append(y_val)
    all_y_pred_probs.append(val_probs)

# Combine all out-of-fold results
all_y_true_int = np.array(all_y_true_int)
all_y_true_onehot = np.vstack(all_y_true_onehot)
all_y_pred_probs = np.vstack(all_y_pred_probs)
all_y_pred_int = np.argmax(all_y_pred_probs, axis=1)

print(f"\n{'='*50}")
print(f"5-Fold Mean Accuracy: {np.mean(fold_accuracies):.4f} ± {np.std(fold_accuracies):.4f}")
print("\nClassification Report (Aggregated 5-Fold OOF):")
print(classification_report(all_y_true_int, all_y_pred_int, target_names=classes_values))


# 4. Plot Confusion Matrices (Raw Counts & Row-Normalized Percentages)
cm_raw = confusion_matrix(all_y_true_int, all_y_pred_int)
cm_norm = cm_raw.astype('float') / cm_raw.sum(axis=1, keepdims=True) * 100

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

sns.heatmap(
    cm_raw, annot=True, fmt='d', cmap='Blues', ax=axes[0],
    xticklabels=classes_values, yticklabels=classes_values, annot_kws={"size": 10}
)
axes[0].set_title("5-Fold Confusion Matrix (Counts)", fontsize=13)
axes[0].set_xlabel("Predicted Labels", fontsize=11)
axes[0].set_ylabel("True Labels", fontsize=11)

sns.heatmap(
    cm_norm, annot=True, fmt='.1f', cmap='Blues', ax=axes[1],
    xticklabels=classes_values, yticklabels=classes_values, annot_kws={"size": 10}
)
axes[1].set_title("5-Fold Confusion Matrix (Normalized %)", fontsize=13)
axes[1].set_xlabel("Predicted Labels", fontsize=11)
axes[1].set_ylabel("True Labels", fontsize=11)

plt.tight_layout()
plt.savefig("images/cm_5fold.png", dpi=600)
plt.show()


# 5. Plot Multi-Class ROC Curves (One-vs-Rest + Micro & Macro Average)
fpr = {}
tpr = {}
roc_auc = {}

for i in range(num_classes):
    fpr[i], tpr[i], _ = roc_curve(all_y_true_onehot[:, i], all_y_pred_probs[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

# Micro-average ROC
fpr["micro"], tpr["micro"], _ = roc_curve(
    all_y_true_onehot.ravel(), all_y_pred_probs.ravel()
)
roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])

# Macro-average ROC
all_fpr = np.unique(np.concatenate([fpr[i] for i in range(num_classes)]))
mean_tpr = np.zeros_like(all_fpr)
for i in range(num_classes):
    mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
mean_tpr /= num_classes

fpr["macro"] = all_fpr
tpr["macro"] = mean_tpr
roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])

plt.figure(figsize=(10, 8))

# Plot micro and macro averages
plt.plot(
    fpr["micro"], tpr["micro"],
    label=f'Micro-average ROC (AUC = {roc_auc["micro"]:.4f})',
    color='deeppink', linestyle=':', linewidth=3
)
plt.plot(
    fpr["macro"], tpr["macro"],
    label=f'Macro-average ROC (AUC = {roc_auc["macro"]:.4f})',
    color='navy', linestyle=':', linewidth=3
)

# Plot per-class ROC curves
colors = plt.cm.tab10(np.linspace(0, 1, num_classes))
for i, color in zip(range(num_classes), colors):
    plt.plot(
        fpr[i], tpr[i], color=color, lw=2,
        label=f'Class {classes_values[i]} (AUC = {roc_auc[i]:.4f})'
    )

plt.plot([0, 1], [0, 1], 'k--', lw=1.5, label='Random Classifier')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('Multi-Class ROC Curves (5-Fold Out-of-Fold)', fontsize=14)
plt.legend(loc="lower right", fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("images/roc_5fold.png", dpi=600)
plt.show()