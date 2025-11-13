import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def generate_description(styles: list, artist_name: str, artwork_title: str):
    prompt = f"""
    Виступи в ролі професійного українського мистецтвознавця та куратора онлайн-галереї 'Art-Culture'.
    Твоє завдання — написати захоплюючий, експертний та доступний опис для картини, який буде опубліковано на сайті.

    Вхідні дані:
    - Назва картини: "{artwork_title}"
    - Автор: {artist_name}
    - Художні стилі, визначені автором: {', '.join(styles)}

    Вимоги до опису:
    1.  **Мова:** Українська.
    2.  **Структура:** Почни з яскравого вступу. В основній частині розкрий ідею роботи, поясни, як риси стилю(ів) '{', '.join(styles)}' проявляються в цій картині. Заверши думкою про значення роботи.
    3.  **Стиль:** Пиши живою, образною мовою. Текст має надихати відвідувача сайту.
    4.  **Обсяг:** Приблизно 3-4 речення.

    Напиши готовий текст опису.
    """
    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            max_tokens=500
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"Помилка при генерації опису: {e}")
        return "На жаль, не вдалося створити опис. Спробуйте пізніше."