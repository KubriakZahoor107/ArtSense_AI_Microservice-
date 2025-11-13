# image_analyzer.py (ФІНАЛЬНА ВЕРСІЯ З ВІДТВОРЕННЯМ МОДЕЛІ)
import io
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model

# --- 1. ЗАВАНТАЖЕННЯ НАЗВ КЛАСІВ ---
CLASS_NAMES = []
try:
    with open('class_names.txt', 'r') as f:
        CLASS_NAMES = [line.strip() for line in f.readlines()]
    print(f"✅ Назви класів успішно завантажено: {CLASS_NAMES}")
except FileNotFoundError:
    print("❌ ПОМИЛКА: Файл 'class_names.txt' не знайдено.")


# --- 2. ВІДТВОРЕННЯ АРХІТЕКТУРИ МОДЕЛІ ---
def create_model(num_classes):
    """Створює точну копію архітектури моделі, яку я навчав на Kaggle."""
    base_model = EfficientNetB0(input_shape=(224, 224, 3), include_top=False, weights=None)  # Ваги не завантажуємо
    base_model.trainable = False  # Неважливо для передбачення

    inputs = tf.keras.Input(shape=(224, 224, 3))
    # Шар аугментації та препроцесингу тут не потрібні, бо ми подаємо вже готове зображення
    x = tf.keras.applications.efficientnet.preprocess_input(inputs)
    x = base_model(x, training=False)
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.4)(x)
    predictions = Dense(num_classes, activation='softmax')(x)
    model = Model(inputs, predictions)
    return model


# --- 3. ЗАВАНТАЖЕННЯ "МОЗКУ" (ВАГІВ) У МОДЕЛЬ ---
WEIGHTS_PATH = 'art_style_classifier_weights.weights.h5'
model = None
if CLASS_NAMES:
    try:
        # Створюємо "тіло" моделі
        model = create_model(num_classes=len(CLASS_NAMES))
        # "Вставляємо" в нього навчений "мозок"
        model.load_weights(WEIGHTS_PATH)
        print("✅ Ваги моделі успішно завантажено.")
    except Exception as e:
        print(f"❌ ПОМИЛКА завантаження вагів моделі: {e}")
        model = None


# --- 4. ФУНКЦІЯ ПЕРЕДБАЧЕННЯ (без змін) ---
def predict_styles(image_bytes: bytes, top_n: int = 3):
    if model is None or not CLASS_NAMES:
        raise RuntimeError("Модель або список класів не завантажено.")

    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize((224, 224))

    img_array = np.array(img)
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array)[0]
    top_indices = np.argsort(predictions)[-top_n:][::-1]

    results = [
        {"style": CLASS_NAMES[i], "confidence": round(float(predictions[i]) * 100, 2)}
        for i in top_indices
    ]
    return results