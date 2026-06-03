import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def plot_training_history(history):
    """
    Plot training and validation loss/accuracy with best epoch marked.

    Args:
        history: Dictionary containing 'loss', 'val_loss', 'accuracy', 'val_accuracy'
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    epochs = range(1, len(history['loss']) + 1)

    # Loss Plot
    ax1.plot(epochs, history['loss'], 'b-', label='Train Loss', linewidth=2)
    ax1.plot(epochs, history['val_loss'], 'r-', label='Val Loss', linewidth=2)

    # Find best validation loss (minimum)
    best_loss_epoch = np.argmin(history['val_loss']) + 1
    best_loss_value = min(history['val_loss'])

    # Mark best loss point
    ax1.plot(best_loss_epoch, best_loss_value, 'ro', markersize=10, markeredgecolor='black', markeredgewidth=1.5)
    ax1.annotate(f'Best Loss\nEpoch {best_loss_epoch}\n{best_loss_value:.4f}',
                 xy=(best_loss_epoch, best_loss_value),
                 xytext=(best_loss_epoch + 2, best_loss_value + 0.2),
                 fontsize=9,
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7))

    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.set_title('Loss over epochs')
    ax1.grid(True, alpha=0.3)

    # Accuracy Plot
    ax2.plot(epochs, history['accuracy'], 'b-', label='Train Accuracy', linewidth=2)
    ax2.plot(epochs, history['val_accuracy'], 'r-', label='Val Accuracy', linewidth=2)

    # Find best validation accuracy (maximum)
    best_acc_epoch = np.argmax(history['val_accuracy']) + 1
    best_acc_value = max(history['val_accuracy'])

    # Mark best accuracy point
    ax2.plot(best_acc_epoch, best_acc_value, 'ro', markersize=10, markeredgecolor='black', markeredgewidth=1.5)
    ax2.annotate(f'Best Accuracy\nEpoch {best_acc_epoch}\n{best_acc_value:.4f} ({best_acc_value * 100:.2f}%)',
                 xy=(best_acc_epoch, best_acc_value),
                 xytext=(best_acc_epoch + 2, best_acc_value - 0.1),
                 fontsize=9,
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7))

    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    ax2.set_title('Accuracy over epochs')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    # Print summary
    print(f"\nTraining Summary:")
    print(f"   Best Validation Loss: {best_loss_value:.4f} at epoch {best_loss_epoch}")
    print(f"   Best Validation Accuracy: {best_acc_value:.4f} ({best_acc_value * 100:.2f}%) at epoch {best_acc_epoch}")


def plot_confusion_matrix(cm, class_names):
    """
    Plot confusion matrix as heatmap.

    Args:
        cm: Confusion matrix from sklearn.metrics.confusion_matrix
        class_names: List of class names
    """
    plt.figure(figsize=(14, 12))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.show()


def plot_per_class_accuracy(per_class_acc: dict,
                            class_names: list,
                            title: str = "Per-Class Accuracy"):
    plt.style.use('ggplot')
    accuracies = [per_class_acc[name] for name in class_names]

    colors = ['green' if acc >= 0.7 else
              'orange' if acc >= 0.5 else
              'red' for acc in accuracies
              ]

    plt.figure(figsize=(14, 8))
    bars = plt.bar(class_names, accuracies, color=colors, edgecolor='black')

    for bar, acc in zip(bars, accuracies):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                 f'{acc:.2%}', ha='center', va='bottom', fontsize=9)

    plt.axhline(y=0.7, color='green', linestyle='--', alpha=0.7, label='Good (≥70%)')
    plt.axhline(y=0.5, color='orange', linestyle='--', alpha=0.7, label='Average (≥50%)')
    plt.ylabel('Accuracy')
    plt.xlabel('Classes')
    plt.title(title)
    plt.xticks(rotation=45, ha='right')
    plt.legend()
    plt.tight_layout()
    plt.show()