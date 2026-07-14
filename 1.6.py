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


# Запрос
prompt = """
Объясни разницу между тарифами Базовый и Премиум
в онлайн-кинотеатре.
"""


def send_request():

    response = client.chat.completions.create(

        model="qwen/qwen-2.5-7b-instruct",

        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],

        # Жадное декодирование
        temperature=0
    )

    return response.choices[0].message.content



try:

    print("=" * 60)
    print("Первый запрос:\n")


    answer1 = send_request()

    print(answer1)



    print("\n" + "=" * 60)
    print("Второй запрос:\n")


    answer2 = send_request()

    print(answer2)



    print("\n" + "=" * 60)


    if answer1 == answer2:
        print("Результаты идентичны.")
        print("Greedy decoding работает корректно.")

    else:
        print("Ответы отличаются.")



except Exception as error:

    print("Ошибка OpenRouter:")
    print(error)



'''
Результат выполнения:

Использовано жадное декодирование:
temperature = 0

Один и тот же запрос был отправлен два раза.

При корректной работе greedy decoding ответы должны быть
идентичными, так как модель выбирает наиболее вероятные токены.

OpenRouter вернул ошибку:
403 Access denied by security policy.
'''