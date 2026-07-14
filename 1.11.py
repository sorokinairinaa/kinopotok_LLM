from openai import OpenAI
from dotenv import load_dotenv
from datetime import datetime
import os


# Загружаем API-ключ
load_dotenv()

api_key = os.getenv("OPENROUTER_API_KEY")


# Клиент OpenRouter
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=api_key
)


# Вопрос пользователя
user_question = "Какие фильмы выходят в кинотеатрах на этой неделе?"


# Дни недели на русском
weekdays = [
    "понедельник",
    "вторник",
    "среда",
    "четверг",
    "пятница",
    "суббота",
    "воскресенье"
]


try:

    print("=" * 70)
    print("Запрос без дополнительного контекста:\n")


    response1 = client.chat.completions.create(

        model="qwen/qwen-2.5-7b-instruct",

        messages=[
            {
                "role": "user",
                "content": user_question
            }
        ]
    )


    print(response1.choices[0].message.content)



    # Получаем текущую дату и время
    now = datetime.now()

    current_date = now.strftime("%d.%m.%Y")
    current_time = now.strftime("%H:%M")

    current_weekday = weekdays[now.weekday()]


    # Создаем динамический system prompt
    system_context = f"""
Ты — ассистент онлайн-кинотеатра КиноПоток.

Сегодня {current_date}, {current_weekday}.
Текущее время: {current_time}.

Используй эту информацию при ответах.
"""


    print("\n" + "=" * 70)
    print("Запрос с динамическим системным контекстом:\n")


    response2 = client.chat.completions.create(

        model="qwen/qwen-2.5-7b-instruct",

        messages=[
            {
                "role": "system",
                "content": system_context
            },
            {
                "role": "user",
                "content": user_question
            }
        ]
    )


    print(response2.choices[0].message.content)



except Exception as error:

    print("Ошибка OpenRouter:")
    print(error)



'''
Результат выполнения:

В первой части запрос отправляется без информации
о текущей дате.

Во второй части текущая дата и время получаются
программно через модуль datetime:

datetime.now()

Затем информация добавляется в системный контекст:

Сегодня {дата}, {день недели}.
Текущее время: {время}.

Таким образом модель получает актуальный контекст
во время выполнения программы.

OpenRouter вернул ошибку:
403 Access denied by security policy.
'''