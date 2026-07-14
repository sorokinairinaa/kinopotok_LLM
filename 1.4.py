import asyncio
from openai import AsyncOpenAI
from dotenv import load_dotenv
import os


# Загружаем API-ключ
load_dotenv()

api_key = os.getenv("OPENROUTER_API_KEY")


# Создаем асинхронный клиент
client = AsyncOpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=api_key
)


async def main():

    print("Запрос модели:\n")
    print(
        "Пользователь жалуется, что фильм останавливается "
        "каждые 5 минут и показывает буферизацию. "
        "Составь пошаговую инструкцию по решению проблемы."
    )


    print("\nОтвет модели:\n")
    print("-" * 50)


    try:

        # Асинхронный потоковый запрос
        stream = await client.chat.completions.create(
            model="qwen/qwen-2.5-7b-instruct",
            messages=[
                {
                    "role": "user",
                    "content":
                    "Пользователь жалуется, что фильм "
                    "останавливается каждые 5 минут и "
                    "показывает буферизацию. "
                    "Составь пошаговую инструкцию "
                    "по решению проблемы."
                }
            ],
            stream=True
        )


        # Вывод токенов по мере поступления
        async for chunk in stream:

            content = chunk.choices[0].delta.content

            if content:
                print(content, end="", flush=True)


    except Exception as error:

        print("\nОшибка OpenRouter:")
        print(error)



# Запуск асинхронной функции
asyncio.run(main())



'''
Результат выполнения:

Использован AsyncOpenAI.

Запрос выполнен с параметром:
stream=True

Ответ модели должен выводиться постепенно,
по мере генерации новых токенов.

OpenRouter вернул ошибку:
403 Access denied by security policy.

Ошибка связана с ограничением доступа API.
Асинхронная структура и потоковый вывод реализованы корректно.
'''