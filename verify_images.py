# verify_images.py (ФІНАЛЬНА ВЕРСІЯ З ПЕРЕВІРКОЮ ЧЕРЕЗ TENSORFLOW)
import os
import tensorflow as tf


def tensorflow_verify_and_clean(directory):
    """
    Проходить по всіх файлах, намагається декодувати кожне зображення за допомогою TensorFlow
    і видаляє ті, які неможливо прочитати.
    """
    print(f"\n--- Глибока перевірка TensorFlow у папці: {directory} ---")
    deleted_count = 0
    for root, _, files in os.walk(directory):
        total_files = len(files)
        if not total_files:
            continue

        print(f"\nПеревірка підпапки: {os.path.basename(root)}")
        for i, filename in enumerate(files):
            print(f"   -> Файл {i + 1}/{total_files}: {filename}", end='\r')

            if filename.lower().endswith(('.png', '.jpg', 'jpeg')):
                filepath = os.path.join(root, filename)
                try:
                    # Читаємо файл як байти
                    image_bytes = tf.io.read_file(filepath)
                    # Намагаємося декодувати його. Це той самий крок, що викликає помилку при навчанні.
                    tf.io.decode_image(image_bytes, channels=3)
                except tf.errors.InvalidArgumentError:
                    # Якщо декодувати не вдалося - файл пошкоджений для TensorFlow
                    print(" " * 120, end='\r')  # Очищуємо рядок прогресу
                    print(f"❌ TF знайшов пошкоджений файл: {filepath}")
                    os.remove(filepath)
                    print(f"   -> ✅ Файл видалено.")
                    deleted_count += 1

    print(" " * 120, end='\r')
    print(f"--- Перевірку завершено. Видалено пошкоджених файлів: {deleted_count} ---")


# --- ЗАПУСК ПЕРЕВІРКИ ---
folders_to_check = ['_training_data', '_validation_data']

for folder in folders_to_check:
    if os.path.isdir(folder):
        tensorflow_verify_and_clean(folder)
    else:
        print(f"⚠️ Папку '{folder}' не знайдено. Пропускаємо.")

print("\n🎉🎉🎉 Фінальне очищення даних завершено!")