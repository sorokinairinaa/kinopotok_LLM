from openai import OpenAI
from dotenv import load_dotenv
import os


# Загружаем API-ключ
load_dotenv()

api_key = os.getenv("OPENROUTER_API_KEY")


# Клиент OpenRouter
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=api_key
)


# Начальная инструкция для модели
system_prompt = """
Ты — ассистент онлайн-кинотеатра КиноПоток.
Помогай пользователям с вопросами о фильмах,
подписках и просмотре контента.
Используй историю диалога для понимания контекста.
"""


# История сообщений
messages = [
    {
        "role": "system",
        "content": system_prompt
    }
]


def send_message(user_text):

    # Добавляем сообщение пользователя
    messages.append(
        {
            "role": "user",
            "content": user_text
        }
    )


    response = client.chat.completions.create(

        model="qwen/qwen-2.5-7b-instruct",

        messages=messages
    )


    answer = response.choices[0].message.content


    # Добавляем ответ модели в историю
    messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )


    return answer



try:

    print("=" * 70)
    print("Первое сообщение пользователя:\n")

    answer1 = send_message(
        "У меня подписка Премиум, но я не вижу фильм Дюна 2 в каталоге. Почему?"
    )

    print(answer1)



    print("\n" + "=" * 70)
    print("Второе сообщение пользователя:\n")

    answer2 = send_message(
        "А когда он там появится?"
    )

    print(answer2)



    print("\n" + "=" * 70)
    print("Третье сообщение пользователя:\n")

    answer3 = send_message(
        "Тогда порекомендуй что-то похожее, пока жду"
    )

    print(answer3)



except Exception as error:

    print("Ошибка OpenRouter:")
    print(error)



'''
Результат выполнения:

Реализован многоходовый диалог с сохранением контекста.

История сообщений хранится в списке messages.

После каждого ответа модели сообщение с ролью assistant
добавляется обратно в историю.

Благодаря этому модель может понять, что вопрос
"А когда он там появится?"
относится к фильму "Дюна 2".

OpenRouter вернул ошибку:
403 Access denied by security policy.
'''