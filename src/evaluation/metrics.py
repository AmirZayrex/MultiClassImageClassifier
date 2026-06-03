import numpy as np
from sklearn.metrics import confusion_matrix, classification_report


def get_predictions(model, test_gen):
    """
    Get predictions and true labels from test generator.

    Args:
        model: Trained Keras model
        test_gen: Test data generator

    Returns:
        y_true: True labels
        y_pred: Predicted labels
    """
    y_true = []
    y_pred = []

    # Iterate through all batches
    for i in range(len(test_gen)):
        batch_images, batch_labels = test_gen[i]

        # Predict
        batch_pred = model.predict(batch_images, verbose=0)
        batch_pred_classes = np.argmax(batch_pred, axis=1)

        y_true.extend(batch_labels)
        y_pred.extend(batch_pred_classes)

    # Convert to numpy arrays
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    print(f"   y_true shape: {y_true.shape}")
    print(f"   y_pred shape: {y_pred.shape}")

    return y_true, y_pred


def get_confusion_matrix(y_true, y_pred):
    """Return confusion matrix."""
    return confusion_matrix(y_true, y_pred)


def get_classification_report(y_true, y_pred, target_names):
    """Return classification report as string."""
    return classification_report(y_true, y_pred, target_names=target_names, zero_division=0)


def get_per_class_accuracy(cm):
    """Calculate accuracy per class from confusion matrix."""
    row_sums = cm.sum(axis=1)
    per_class_acc = np.zeros(len(cm))
    for i in range(len(cm)):
        if row_sums[i] > 0:
            per_class_acc[i] = cm[i, i] / row_sums[i]
        else:
            per_class_acc[i] = 0.0
    return per_class_acc