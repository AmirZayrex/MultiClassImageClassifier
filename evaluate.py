import pickle
from tensorflow.keras.models import load_model
from src.data.loader import load_data_paths
from src.data.splitter import stratified_split
from src.preprocessing.encoder import create_class_mapping, encode_labels
from src.data.dataset import ImageDataGenerator
from src.evaluation.evaluator import evaluate_on_test
from src.evaluation.metrics import get_predictions, get_confusion_matrix, get_classification_report, get_per_class_accuracy
from src.evaluation.visualization import plot_training_history, plot_confusion_matrix

# 1. Load data and create test generator
print("Loading data...")
image_paths, labels = load_data_paths("data/Dataset")
_, _, test_paths, _, _, test_labels = stratified_split(image_paths, labels)
class_to_idx, idx_to_class, num_classes = create_class_mapping(labels)
test_labels_enc = encode_labels(test_labels, class_to_idx)
test_gen = ImageDataGenerator(
    test_paths, test_labels_enc,
    batch_size=32,
    target_size=(128, 128),
    shuffle=False,
    augment=False
)

# 2. Load trained model
print("\nLoading model...")
model = load_model("artifacts/best_model.keras")

# 3. Evaluate
print("\nEvaluating on test set...")
loss, accuracy = evaluate_on_test(model, test_gen)
print(f"Test Loss: {loss:.4f}")
print(f"Test Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")

# 4. Get predictions and metrics
print("\nGenerating predictions...")
y_true, y_pred = get_predictions(model, test_gen)
cm = get_confusion_matrix(y_true, y_pred)
per_class_acc = get_per_class_accuracy(cm)

# 5. Print per-class accuracy
class_names = [idx_to_class[i] for i in range(num_classes)]
print("\nPer-class Accuracy:")
for i, acc in enumerate(per_class_acc):
    print(f"   {class_names[i]}: {acc:.4f} ({acc*100:.2f}%)")

# 6. Print classification report
print("\nClassification Report:")
print(get_classification_report(y_true, y_pred, class_names))

# 7. Load and plot training history
print("\nLoading training history...")
try:
    with open("artifacts/history.pkl", "rb") as f:
        history = pickle.load(f)
    plot_training_history(history)
except FileNotFoundError:
    print("history.pkl not found. Skipping training history plot.")

# 8. Plot confusion matrix
print("\nPlotting confusion matrix...")
plot_confusion_matrix(cm, class_names)


from src.evaluation.visualization import plot_per_class_accuracy
per_class_acc_dict = {class_names[i]: per_class_acc[i] for i in range(len(class_names))}
plot_per_class_accuracy(per_class_acc_dict, class_names, "Test Set Per-Class Accuracy")