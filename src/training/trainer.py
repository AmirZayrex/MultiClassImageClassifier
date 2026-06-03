import os
import pickle
import numpy as np
from sklearn.utils import compute_class_weight
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from src.models.cnn_baseline import build_cnn_baseline

def train_model(
        train_gen,
        val_gen,
        num_classes: int = 11,
        input_shape: tuple = (128, 128, 3),
        epochs: int = 50,
        learning_rate: float = 0.001,
        patience_early_stop: int = 7,
        patience_reduce_lr: int = 3,
        save_dir: str = "artifacts",
):
    """
    Train CNN model with callbacks and class weighting.

    Args:
        train_gen: Training data generator
        val_gen: Validation data generator
        num_classes: Number of output classes
        input_shape: Input image dimensions
        epochs: Maximum number of epochs
        learning_rate: Initial learning rate
        patience_early_stop: Patience for early stopping
        patience_reduce_lr: Patience for reducing learning rate
        save_dir: Directory to save artifacts

    Returns:
        model: Trained Keras model
        history: Training history object
    """
    os.makedirs(save_dir, exist_ok=True)

    model = build_cnn_baseline(
        input_shape=input_shape,
        num_classes=num_classes,
        dropout_rate=0.5
    )

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )


    class_weight_dict = {
        0: 0.85,  # 206
        1: 0.85,  # bird
        2: 0.85,  # carpet
        3: 2.0,  # cat
        4: 0.95,  # cellphone
        5: 0.70,  # dog
        6: 1.8,  # fish
        7: 2.2,  # horse
        8: 0.85,  # labtop
        9: 1.0,  # perfume
        10: 1.8  # sheap
    }

    # class_weight_dict = None
    # if use_class_weight:
    #
    #     unique_classes = np.unique(train_labels)
    #     class_weights = compute_class_weight(
    #         class_weight='balanced',
    #         classes=unique_classes,
    #         y=train_labels
    #     )
    #     class_weight_dict = dict(enumerate(class_weights))
    #
    #     for class_idx, weight in class_weight_dict.items():
    #         print(f"      Class {class_idx}: {weight:.4f}")

    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=patience_early_stop,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=patience_reduce_lr,
            min_lr=1e-6,
            verbose=1
        ),
        ModelCheckpoint(
            filepath=os.path.join(save_dir, 'best_model.keras'),
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        )
    ]

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1,
        class_weight=class_weight_dict
    )

    # Save final model
    model.save(os.path.join(save_dir, "final_model.keras"))

    # Save history
    with open(os.path.join(save_dir, "history.pkl"), "wb") as f:
        pickle.dump(history.history, f)

    print(f"\nTraining complete!")
    print(f"   Best model saved to: {save_dir}/best_model.keras")
    print(f"   Final model saved to: {save_dir}/final_model.keras")
    print(f"   History saved to: {save_dir}/history.pkl")

    return model, history