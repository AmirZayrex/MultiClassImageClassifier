import cv2
import numpy as np
from tensorflow.keras.models import load_model
from typing import Tuple, Dict, Any, List

class Predictor:
    _instance = None
    _model = None
    class_names = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance


    def load_model(self, model: str = "./artifacts/best_model.keras"):
        if self._model is None:
            self._model = load_model(model)
        return self._model


    def set_class_names(self, class_names: list):
        self._class_names = class_names


    def preprocess_image(self,
                         image_path: str,
                         target_size: Tuple[int, int] = (128, 128)
                         ) -> np.ndarray:
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(f"Could not load image {image_path}")

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, target_size)
        img = img.astype("float32") / 255
        img = np.expand_dims(img, axis=0)
        return img


    def predict(self,
                image_path: str,
                top_k: int = 3
                ) -> Dict[str, Any]:
        if self._model is None:
            raise AttributeError("Model not loaded")

        if self._class_names is None:
            raise AttributeError("class_names not loaded")

        img = self.preprocess_image(image_path)

        predictions = self._model.predict(img, verbose=0)[0]

        top_indices = np.argsort(predictions)[::-1][:top_k]

        # Build result
        top_k_predictions = [
            (self._class_names[idx], float(predictions[idx]))
            for idx in top_indices
        ]

        predicted_idx = np.argmax(predictions)
        predicted_class = self._class_names[predicted_idx]
        confidence = predictions[predicted_idx]

        return {
            'predicted_class': predicted_class,
            'confidence': confidence,
            'top_k_predictions': top_k_predictions,
            'all_probabilities': list(predictions),
            'class_names': self._class_names
        }

    def predict_batch(self,
                      image_paths: List[str],
                      top_k: int = 3) -> list:
        results = list()
        for image_path in image_paths:
            try:
                res = self.predict(image_path, top_k)
                results.append(res)
            except Exception as e:
                results.append({"error": str(e), 'image_path': image_path})
        return results

# Singleton instance
_predictor = None

def get_predictor() -> Predictor:
    global _predictor
    if _predictor is None:
        _predictor = Predictor()
    return _predictor
