# prepare_dataset.py
import os
import shutil
import random

# --- НАЛАШТУВАННЯ ---
# 1. ❗️ Це мій шлях до папки, де лежать мої розпаковані стилі
SOURCE_DATA_DIR = '12 стилей повних'

# 2. Назви папок, куди ми будемо складати дані
TRAIN_DIR = '_training_data'
VALIDATION_DIR = '_validation_data'

# 3. Відсоток даних, який піде на навчання (решта - на валідацію)
SPLIT_RATIO = 0.8

# --- Створення необхідних папок ---
if os.path.exists(TRAIN_DIR):
    shutil.rmtree(TRAIN_DIR)  # Видаляємо стару папку, якщо вона існує
if os.path.exists(VALIDATION_DIR):
    shutil.rmtree(VALIDATION_DIR)

os.makedirs(TRAIN_DIR)
os.makedirs(VALIDATION_DIR)

print("✅ Папки для навчальних та валідаційних даних створено.")

# --- Процес розподілу ---
style_folders = [f for f in os.listdir(SOURCE_DATA_DIR) if not f.startswith('.')]

for style in style_folders:
    print(f"Обробка стилю: {style}...")

    # Створюю підпапки для кожного стилю всередині train та validation
    os.makedirs(os.path.join(TRAIN_DIR, style))
    os.makedirs(os.path.join(VALIDATION_DIR, style))

    # Отримую список всіх файлів для поточного стилю
    style_path = os.path.join(SOURCE_DATA_DIR, style)

    # Деякі датасети мають зайву підпапку з такою ж назвою. Перевіряємо це.
    if os.path.isdir(os.path.join(style_path, style)):
        style_path = os.path.join(style_path, style)

    all_files = [f for f in os.listdir(style_path) if f.lower().endswith(('png', 'jpg', 'jpeg'))]
    random.shuffle(all_files)  # Перемішуємо файли

    # Визначаю, скільки файлів піде на навчання
    split_point = int(len(all_files) * SPLIT_RATIO)

    train_files = all_files[:split_point]
    validation_files = all_files[split_point:]

    # Копіюю файли у відповідні папки
    for f in train_files:
        shutil.copy(os.path.join(style_path, f), os.path.join(TRAIN_DIR, style))

    for f in validation_files:
        shutil.copy(os.path.join(style_path, f), os.path.join(VALIDATION_DIR, style))

print("\n🎉 Розподіл даних завершено!")
print(f"Дані для навчання знаходяться в папці: {TRAIN_DIR}")
print(f"Дані для валідації знаходяться в папці: {VALIDATION_DIR}")