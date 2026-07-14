from openai import OpenAI
from dotenv import load_dotenv
from jinja2 import Template
import os


# Загружаем API-ключ из .env
load_dotenv()

api_key = os.getenv("OPENROUTER_API_KEY")


# Создаем клиент OpenRouter
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=api_key
)


# Шаблон динамического промпта
prompt_template = """
Ты — ассистент службы поддержки онлайн-кинотеатра "КиноПоток".

Информация о пользователе:
Имя: {{ user_name }}
Тип подписки: {{ subscription_type }}
Категория проблемы: {{ issue_category }}
Устройство: {{ device }}

Ответь пользователю вежливо и помоги решить проблему.
"""


# Создаем шаблон Jinja2
template = Template(prompt_template)


# Данные пользователей
users = [
    {
        "user_name": "Алексей",
        "subscription_type": "Базовая",
        "issue_category": "оплата",
        "device": "смартфон"
    },
    {
        "user_name": "Мария",
        "subscription_type": "Премиум",
        "issue_category": "воспроизведение",
        "device": "Smart TV"
    }
]


# Генерация промптов и отправка запросов
for user in users:

    # Подстановка переменных в шаблон
    prompt = template.render(**user)

    print("\n" + "=" * 60)
    print("Сформированный промпт:")
    print(prompt)


    try:
        response = client.chat.completions.create(
            model="qwen/qwen-2.5-7b-instruct",
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )


        print("\nОтвет модели:")
        print(response.choices[0].message.content)


    except Exception as error:

        print("\nОшибка при запросе к OpenRouter:")
        print(error)



'''
Результат выполнения:

Jinja2 успешно сформировал динамические промпты.

Вариант 1:
Пользователь: Алексей
Подписка: Базовая
Категория проблемы: оплата
Устройство: смартфон

Вариант 2:
Пользователь: Мария
Подписка: Премиум
Категория проблемы: воспроизведение
Устройство: Smart TV

Переменные:
{{ user_name }}
{{ subscription_type }}
{{ issue_category }}
{{ device }}

были успешно заменены реальными значениями.

Запросы к OpenRouter были выполнены, однако сервер вернул ошибку:
403 Access denied by security policy.

Ошибка связана с ограничением доступа API, а не с работой Jinja2.
'''