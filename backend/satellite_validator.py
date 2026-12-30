import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "models" / "satellite_classifier.keras"

classifier = (
    tf.keras.models.load_model(MODEL_PATH, compile=False)
    if MODEL_PATH.exists()
    else None
)


def validate_satellite_image(image):

    if classifier is None:
        return False, "Satellite classifier model is missing."

    try:
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image.astype(np.uint8)).convert("RGB")
        else:
            image = image.convert("RGB")

        image = image.resize((224, 224))

        arr = np.asarray(image, dtype=np.float32)
        arr = np.expand_dims(arr, axis=0)

        prediction = classifier.predict(arr, verbose=0)

        print("CLASSIFIER RAW OUTPUT:", prediction)

        probability = float(prediction[0][0])

        print("SATELLITE SCORE:", probability)

        if probability < 0.60:
            return False, "Invalid image! Please upload a satellite image."

        return True, ""

    except Exception as e:
        print("VALIDATION ERROR:", str(e))
        return False, "Unable to verify image."