from src.data.loader import load_data_paths
from src.data.splitter import stratified_split
from src.preprocessing.encoder import create_class_mapping, encode_labels
from src.data.dataset import ImageDataGenerator
from src.training.trainer import train_model

# Load and split
image_paths, labels = load_data_paths("data/Dataset")
train_paths, val_paths, test_paths, train_labels, val_labels, test_labels = stratified_split(
    image_paths, labels,
    train_ratio=0.7,
    val_ratio=0.15,
    test_ratio=0.15
)

# Create mapping and encode
class_to_idx, idx_to_class, num_classes = create_class_mapping(labels)
train_labels_enc = encode_labels(train_labels, class_to_idx)
val_labels_enc = encode_labels(val_labels, class_to_idx)

# Create generators
train_gen = ImageDataGenerator(
    train_paths, train_labels_enc,
    batch_size=32,
    target_size=(128, 128),
    shuffle=True,
    augment=True,
    oversample_classes=[3, 6, 7, 10]  # cat, fish, horse, sheep
)

val_gen = ImageDataGenerator(
    val_paths, val_labels_enc,
    batch_size=32,
    target_size=(128, 128),
    shuffle=False,
    augment=False
    # No Oversampling for validation
)

# Train model with fewer epochs for testing
model, history = train_model(
    train_gen,
    val_gen,
    train_labels=train_labels_enc,
    num_classes=num_classes,
    epochs=40,
    save_dir="artifacts",
    use_class_weight=True,
)

print(f"\nTest training completed!")
print(f"   Final training accuracy: {history.history['accuracy'][-1]:.4f}")
print(f"   Final validation accuracy: {history.history['val_accuracy'][-1]:.4f}")