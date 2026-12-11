"""
DermaScan AI — Skin lesion classification (benign vs malignant) on HAM10000
Model: EfficientNetB0 (transfer learning + fine-tuning), TensorFlow/Keras

Steps:
  1. Download the HAM10000 dataset from Kaggle
  2. Train + evaluate the CNN (lesion-level split, no leakage)
  3. (Optional) CNN/ABCDE fusion-weight sweep
  4. Baseline comparison, k-fold cross-validation, error analysis

Before running, set your Kaggle token as an environment variable:
  export KAGGLE_API_TOKEN="your_token_here"
(In Colab: os.environ['KAGGLE_API_TOKEN'] = getpass())
Never commit your token to GitHub.
"""

import os
import subprocess
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras import layers, models
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (classification_report, roc_auc_score, average_precision_score,
                             confusion_matrix, ConfusionMatrixDisplay, accuracy_score,
                             precision_score, recall_score, f1_score)

DATA_DIR = '/content/data'
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS_HEAD = 8
EPOCHS_FINE = 10
MALIGNANT = ['akiec', 'bcc', 'mel']


# ============================================================
# STEP 1 — Download dataset
# ============================================================
def download_dataset():
    if 'KAGGLE_API_TOKEN' not in os.environ:
        raise RuntimeError("Set the KAGGLE_API_TOKEN environment variable first.")
    subprocess.run(['pip', 'install', '-q', '--upgrade', 'kaggle'], check=True)
    subprocess.run(['kaggle', 'datasets', 'download', '-d', 'kmader/skin-cancer-mnist-ham10000',
                    '-p', DATA_DIR, '--unzip'], check=True)
    meta = pd.read_csv(f'{DATA_DIR}/HAM10000_metadata.csv')
    print(meta.shape)
    print(meta['dx'].value_counts())


# ============================================================
# STEP 2 — Data preparation
# ============================================================
def get_output_dir():
    """Use Google Drive in Colab so results survive a reset; local folder otherwise."""
    try:
        from google.colab import drive
        drive.mount('/content/drive')
        out_dir = '/content/drive/MyDrive/dermascan_results'
    except ImportError:
        out_dir = './dermascan_results'
    os.makedirs(out_dir, exist_ok=True)
    print("Results will be saved to:", out_dir)
    return out_dir


def load_metadata():
    meta = pd.read_csv(f'{DATA_DIR}/HAM10000_metadata.csv')
    img_paths = {}
    for folder in ['HAM10000_images_part_1', 'HAM10000_images_part_2']:
        folder_path = os.path.join(DATA_DIR, folder)
        if os.path.isdir(folder_path):
            for f in os.listdir(folder_path):
                img_paths[f.replace('.jpg', '')] = os.path.join(folder_path, f)

    meta['path'] = meta['image_id'].map(img_paths)
    n_before = len(meta)
    meta = meta.dropna(subset=['path']).reset_index(drop=True)
    print(f"Images matched to files: {len(meta)} (dropped {n_before - len(meta)})")

    meta['label'] = meta['dx'].apply(lambda x: 1 if x in MALIGNANT else 0)
    print("Class balance (0=benign, 1=malignant):\n", meta['label'].value_counts())
    return meta


def lesion_level_split(meta):
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    train_idx, temp_idx = next(gss1.split(meta, groups=meta['lesion_id']))
    train_df = meta.iloc[train_idx].reset_index(drop=True)
    temp_df = meta.iloc[temp_idx].reset_index(drop=True)

    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
    val_idx, test_idx = next(gss2.split(temp_df, groups=temp_df['lesion_id']))
    val_df = temp_df.iloc[val_idx].reset_index(drop=True)
    test_df = temp_df.iloc[test_idx].reset_index(drop=True)
    print(f"Train: {len(train_df)}  Val: {len(val_df)}  Test: {len(test_df)}")

    assert not (set(train_df.lesion_id) & set(test_df.lesion_id)), "LEAKAGE train/test"
    assert not (set(train_df.lesion_id) & set(val_df.lesion_id)), "LEAKAGE train/val"
    assert not (set(val_df.lesion_id) & set(test_df.lesion_id)), "LEAKAGE val/test"
    print("No lesion-level leakage between splits.")
    return train_df, val_df, test_df


def load_and_preprocess(path, label):
    # Raw [0,255] pixels — EfficientNetB0 rescales internally, so NO /255
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE))
    return img, label


def make_dataset(df, training=False):
    ds = tf.data.Dataset.from_tensor_slices((df['path'].values, df['label'].values))
    ds = ds.map(load_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        ds = ds.shuffle(1000)
        ds = ds.map(lambda x, y: (tf.image.random_flip_left_right(x), y))
        ds = ds.map(lambda x, y: (tf.image.random_flip_up_down(x), y))
        ds = ds.map(lambda x, y: (tf.image.random_brightness(x, max_delta=25.0), y))
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


# ============================================================
# STEP 3 — Model
# ============================================================
def build_model(input_shape=(IMG_SIZE, IMG_SIZE, 3)):
    base = EfficientNetB0(include_top=False, weights='imagenet', input_shape=input_shape)
    base.trainable = False
    inputs = layers.Input(shape=input_shape)
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(1, activation='sigmoid')(x)
    return models.Model(inputs, outputs), base


def train_and_evaluate():
    tf.random.set_seed(42)
    np.random.seed(42)
    out_dir = get_output_dir()

    meta = load_metadata()
    train_df, val_df, test_df = lesion_level_split(meta)

    w = compute_class_weight('balanced', classes=np.unique(train_df['label']), y=train_df['label'])
    class_weight = {0: w[0], 1: w[1]}
    print("Class weights:", class_weight)

    train_ds = make_dataset(train_df, training=True)
    val_ds = make_dataset(val_df)
    test_ds = make_dataset(test_df)

    metrics = ['accuracy', tf.keras.metrics.AUC(name='auc'), tf.keras.metrics.Recall(name='recall')]
    model, base = build_model()

    # Stage 1 — train the head
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss='binary_crossentropy', metrics=metrics)
    history1 = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_HEAD, class_weight=class_weight,
                         callbacks=[tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)])

    # Stage 2 — fine-tune the last 30 layers
    base.trainable = True
    for layer in base.layers[:-30]:
        layer.trainable = False
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-5), loss='binary_crossentropy', metrics=metrics)
    history2 = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_FINE, class_weight=class_weight,
                         callbacks=[tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)])

    model.save(f'{out_dir}/skin_cancer_cnn.keras')
    print("Model saved to", out_dir)

    # Evaluate on held-out test set
    y_true = test_df['label'].values
    y_pred_prob = model.predict(test_ds).ravel()
    y_pred = (y_pred_prob > 0.5).astype(int)

    test_df['true_label'] = y_true
    test_df['pred_prob'] = y_pred_prob
    test_df['pred_label'] = y_pred
    test_df.to_csv(f'{out_dir}/test_predictions.csv', index=False)
    train_df.to_csv(f'{out_dir}/train_split.csv', index=False)
    val_df.to_csv(f'{out_dir}/val_split.csv', index=False)

    print("\n================ RESULTS ================\n")
    print(classification_report(y_true, y_pred, target_names=['benign', 'malignant'], digits=4))
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    print(f"ROC-AUC:     {roc_auc_score(y_true, y_pred_prob):.4f}")
    print(f"PR-AUC (AP): {average_precision_score(y_true, y_pred_prob):.4f}")
    print(f"Sensitivity: {tp / (tp + fn):.4f}")
    print(f"Specificity: {tn / (tn + fp):.4f}")
    print("Confusion matrix:\n", cm)

    ConfusionMatrixDisplay(cm, display_labels=['benign', 'malignant']).plot(cmap='Blues')
    plt.title('Confusion Matrix — Test Set')
    plt.savefig(f'{out_dir}/confusion_matrix.png', dpi=150, bbox_inches='tight')
    plt.show()

    plt.figure()
    plt.plot(history1.history['accuracy'] + history2.history['accuracy'], label='train acc')
    plt.plot(history1.history['val_accuracy'] + history2.history['val_accuracy'], label='val acc')
    plt.axvline(x=len(history1.history['accuracy']) - 1, color='gray', linestyle='--', label='fine-tuning starts')
    plt.legend(); plt.title('Training Accuracy'); plt.xlabel('Epoch'); plt.ylabel('Accuracy')
    plt.savefig(f'{out_dir}/training_curve.png', dpi=150, bbox_inches='tight')
    plt.show()

    return model, train_df, val_df, test_df, y_true, y_pred, y_pred_prob


# ============================================================
# STEP 4 (optional) — CNN/ABCDE fusion sweep
# Needs abcde_norm: ABCDE scores for the test set, scaled to [0,1]
# ============================================================
def alpha_sweep(y_true, y_pred_prob, abcde_norm):
    results = []
    for alpha in np.arange(0.0, 1.05, 0.1):  # 0.0 = ABCDE-only, 1.0 = CNN-only
        fused_pred = ((alpha * y_pred_prob + (1 - alpha) * abcde_norm) > 0.5).astype(int)
        results.append({
            'alpha': alpha,
            'accuracy': accuracy_score(y_true, fused_pred),
            'f1': f1_score(y_true, fused_pred, zero_division=0),
            'recall_malignant': recall_score(y_true, fused_pred, zero_division=0),
            'precision_malignant': precision_score(y_true, fused_pred, zero_division=0),
        })
    sweep_df = pd.DataFrame(results)
    print(sweep_df.to_string(index=False))
    sweep_df.to_csv('alpha_sweep_results.csv', index=False)

    plt.figure(figsize=(7, 5))
    for col, label in [('accuracy', 'Accuracy'), ('f1', 'F1 (malignant)'),
                       ('recall_malignant', 'Recall (malignant)'),
                       ('precision_malignant', 'Precision (malignant)')]:
        plt.plot(sweep_df['alpha'], sweep_df[col], marker='o', label=label)
    plt.xlabel('Alpha (weight on CNN; 1-alpha is weight on ABCDE)')
    plt.ylabel('Score'); plt.title('Effect of CNN/ABCDE Fusion Weight')
    plt.legend(); plt.grid(alpha=0.3)
    plt.savefig('alpha_sweep.png', dpi=150, bbox_inches='tight')
    plt.show()
    return sweep_df


# ============================================================
# STEP 5 — Baselines, cross-validation, error analysis
# ============================================================
def extract_handcrafted_features(path):
    import cv2
    img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (128, 128))
    color_feats = img.reshape(-1, 3).mean(axis=0).tolist() + img.reshape(-1, 3).std(axis=0).tolist()
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    texture_feat = cv2.Laplacian(gray, cv2.CV_64F).var()
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    compactness = 0
    if contours:
        c = max(contours, key=cv2.contourArea)
        area, perimeter = cv2.contourArea(c), cv2.arcLength(c, True)
        compactness = (perimeter ** 2) / (4 * np.pi * area) if area > 0 else 0
    return color_feats + [texture_feat, compactness]


def baseline_comparison(train_df, test_df, y_true, y_pred, y_pred_prob):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.svm import SVC
    from sklearn.preprocessing import StandardScaler

    print("Extracting handcrafted features...")
    X_train = np.array([extract_handcrafted_features(p) for p in train_df['path'].values])
    X_test = np.array([extract_handcrafted_features(p) for p in test_df['path'].values])
    scaler = StandardScaler()
    X_train, X_test = scaler.fit_transform(X_train), scaler.transform(X_test)
    y_tr, y_te = train_df['label'].values, test_df['label'].values

    baselines = {
        'Random Forest': RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42),
        'SVM (RBF)': SVC(kernel='rbf', class_weight='balanced', probability=True, random_state=42),
    }
    rows = []
    for name, clf in baselines.items():
        clf.fit(X_train, y_tr)
        preds, probs = clf.predict(X_test), clf.predict_proba(X_test)[:, 1]
        rows.append({'Model': name, 'Accuracy': accuracy_score(y_te, preds),
                     'Precision': precision_score(y_te, preds), 'Recall': recall_score(y_te, preds),
                     'F1': f1_score(y_te, preds), 'AUC': roc_auc_score(y_te, probs)})
    rows.append({'Model': 'CNN (EfficientNetB0)', 'Accuracy': accuracy_score(y_true, y_pred),
                 'Precision': precision_score(y_true, y_pred), 'Recall': recall_score(y_true, y_pred),
                 'F1': f1_score(y_true, y_pred), 'AUC': roc_auc_score(y_true, y_pred_prob)})
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv('baseline_comparison.csv', index=False)
    return df


def cross_validation(train_df, val_df, n_folds=5, epochs_per_fold=6):
    cv_pool = pd.concat([train_df, val_df]).reset_index(drop=True)
    gkf = GroupKFold(n_splits=n_folds)
    fold_metrics = []
    for fold_idx, (tr_idx, va_idx) in enumerate(gkf.split(cv_pool, groups=cv_pool['lesion_id'])):
        print(f"\n--- Fold {fold_idx + 1}/{n_folds} ---")
        fold_train, fold_val = cv_pool.iloc[tr_idx], cv_pool.iloc[va_idx]
        fold_model, _ = build_model()
        fold_model.compile(optimizer='adam', loss='binary_crossentropy',
                           metrics=['accuracy', tf.keras.metrics.AUC(name='auc')])
        fold_model.fit(make_dataset(fold_train), validation_data=make_dataset(fold_val),
                       epochs=epochs_per_fold, verbose=1)

        val_probs = fold_model.predict(make_dataset(fold_val)).ravel()
        val_preds = (val_probs > 0.5).astype(int)
        val_labels = fold_val['label'].values
        fold_metrics.append({
            'Fold': fold_idx + 1,
            'Accuracy': accuracy_score(val_labels, val_preds),
            'Precision': precision_score(val_labels, val_preds, zero_division=0),
            'Recall': recall_score(val_labels, val_preds, zero_division=0),
            'F1': f1_score(val_labels, val_preds, zero_division=0),
            'AUC': roc_auc_score(val_labels, val_probs),
        })
        tf.keras.backend.clear_session()

    cv_df = pd.DataFrame(fold_metrics)
    print(cv_df.to_string(index=False))
    for col in ['Accuracy', 'Precision', 'Recall', 'F1', 'AUC']:
        print(f"{col}: {cv_df[col].mean():.4f} ± {cv_df[col].std():.4f}")
    cv_df.to_csv('cross_validation_results.csv', index=False)
    return cv_df


def error_analysis(test_df, y_true, y_pred, y_pred_prob):
    print(classification_report(y_true, y_pred, target_names=['benign', 'malignant'], digits=4))
    test_df = test_df.reset_index(drop=True)
    test_df['true_label'], test_df['pred_label'], test_df['pred_prob'] = y_true, y_pred, y_pred_prob
    errors = test_df[test_df['true_label'] != test_df['pred_label']].copy()
    errors['error_type'] = np.where(errors['true_label'] == 1,
                                    'False Negative (missed malignant)', 'False Positive')

    print(f"\nTotal misclassified: {len(errors)} / {len(test_df)} ({len(errors) / len(test_df) * 100:.1f}%)")
    print(errors['error_type'].value_counts())

    fn = errors[errors['error_type'].str.contains('False Negative')]
    if len(fn) > 0 and 'localization' in fn.columns:
        print("\nFalse negatives by localization:")
        print(fn['localization'].value_counts())

    errors['confidence'] = (errors['pred_prob'] - 0.5).abs()
    print("\nMost confidently wrong predictions:")
    print(errors.sort_values('confidence', ascending=False).head(5)
          [['image_id', 'dx', 'error_type', 'pred_prob', 'age', 'sex', 'localization']])
    errors.to_csv('error_analysis.csv', index=False)
    return errors


# ============================================================
# Main
# ============================================================
if __name__ == '__main__':
    if not os.path.exists(f'{DATA_DIR}/HAM10000_metadata.csv'):
        download_dataset()

    model, train_df, val_df, test_df, y_true, y_pred, y_pred_prob = train_and_evaluate()

    baseline_comparison(train_df, test_df, y_true, y_pred, y_pred_prob)
    error_analysis(test_df, y_true, y_pred, y_pred_prob)
    # Cross-validation retrains 5 models — slow. Uncomment to run:
    # cross_validation(train_df, val_df)
    # Fusion sweep needs ABCDE scores for the test set:
    # alpha_sweep(y_true, y_pred_prob, abcde_norm)
