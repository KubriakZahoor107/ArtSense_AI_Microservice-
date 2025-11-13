# train_model.py (ФІНАЛЬНА ВЕРСІЯ З АУГМЕНТАЦІЄЮ ТА FINE-TUNING)
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import RandomFlip, RandomRotation, RandomZoom
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import matplotlib.pyplot as plt

# --- 1. Налаштування параметрів ---
TRAINING_DATA_PATH = '_training_data'
VALIDATION_DATA_PATH = '_validation_data'
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
INITIAL_EPOCHS = 10
FINE_TUNE_EPOCHS = 10
TOTAL_EPOCHS = INITIAL_EPOCHS + FINE_TUNE_EPOCHS

# --- 2. Завантаження даних ---
print("Завантаження навчальних даних...")
train_dataset = tf.keras.preprocessing.image_dataset_from_directory(
    TRAINING_DATA_PATH, seed=42, image_size=IMG_SIZE, batch_size=BATCH_SIZE)

print("Завантаження валідаційних даних...")
validation_dataset = tf.keras.preprocessing.image_dataset_from_directory(
    VALIDATION_DATA_PATH, seed=42, image_size=IMG_SIZE, batch_size=BATCH_SIZE)

class_names = train_dataset.class_names
NUM_CLASSES = len(class_names)
print(f"Знайдено {NUM_CLASSES} класів: {class_names}")

with open('class_names.txt', 'w') as f:
    for item in class_names:
        f.write(f"{item}\n")
print("✅ Назви класів збережено у файл class_names.txt")

AUTOTUNE = tf.data.AUTOTUNE
train_dataset = train_dataset.cache().prefetch(buffer_size=AUTOTUNE)
validation_dataset = validation_dataset.cache().prefetch(buffer_size=AUTOTUNE)

# --- 3. Створення шару аугментації ---
data_augmentation = Sequential([
    RandomFlip("horizontal"),
    RandomRotation(0.2),
    RandomZoom(0.2),
], name="data_augmentation")

# --- 4. Побудова моделі ---
base_model = MobileNetV2(input_shape=IMG_SIZE + (3,), include_top=False, weights='imagenet')
base_model.trainable = False

inputs = tf.keras.Input(shape=IMG_SIZE + (3,))
x = data_augmentation(inputs)
x = base_model(x, training=False)
x = GlobalAveragePooling2D()(x)
x = Dropout(0.5)(x)
predictions = Dense(NUM_CLASSES, activation='softmax')(x)
model = Model(inputs, predictions)

model.compile(optimizer=Adam(learning_rate=0.001),
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

print("--- Архітектура моделі для початкового навчання ---")
model.summary()

# --- 5. ЕТАП 1: Початкове навчання "голови" моделі ---
print("\n🚀 ЕТАП 1: Починаємо початкове тренування...")
history = model.fit(train_dataset,
                    epochs=INITIAL_EPOCHS,
                    validation_data=validation_dataset)

# --- 6. ЕТАП 2: Тонке налаштування (Fine-Tuning) ---
print("\n🚀 ЕТАП 2: Починаємо тонке налаштування (Fine-Tuning)...")
base_model.trainable = True # Розморожуємо базову модель

# Залишимо "замороженими" нижні шари, а будемо тренувати тільки верхні
fine_tune_at = 100 # Кількість шарів з кінця, які будемо тренувати
for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False

# Компілюємо модель з ДУЖЕ низькою швидкістю навчання
model.compile(loss='sparse_categorical_crossentropy',
              optimizer=Adam(learning_rate=1e-5), # 0.00001
              metrics=['accuracy'])

print("\n--- Архітектура моделі для Fine-Tuning ---")
model.summary()

history_fine = model.fit(train_dataset,
                         epochs=TOTAL_EPOCHS,
                         initial_epoch=history.epoch[-1],
                         validation_data=validation_dataset)

# --- 7. Збереження фінальної моделі ---
MODEL_SAVE_PATH = 'art_style_classifier.h5'
model.save(MODEL_SAVE_PATH)
print(f"✅ Модель успішно навчено та збережено у файл: {MODEL_SAVE_PATH}")

# --- 8. Візуалізація результатів ---
acc = history.history['accuracy'] + history_fine.history['accuracy']
val_acc = history.history['val_accuracy'] + history_fine.history['val_accuracy']
loss = history.history['loss'] + history_fine.history['loss']
val_loss = history.history['val_loss'] + history_fine.history['val_loss']

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(acc, label='Точність (тренування)')
plt.plot(val_acc, label='Точність (валідація)')
plt.axvline(x=INITIAL_EPOCHS - 1, color='r', linestyle='--', label='Початок Fine-Tuning')
plt.title('Графік точності')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(loss, label='Втрати (тренування)')
plt.plot(val_loss, label='Втрати (валідація)')
plt.axvline(x=INITIAL_EPOCHS - 1, color='r', linestyle='--', label='Початок Fine-Tuning')
plt.title('Графік втрат')
plt.legend()

plt.savefig('training_results.png')
print("✅ Графіки результатів збережено у файл training_results.png")
plt.show()