from openai import OpenAI
from dotenv import load_dotenv
import os


# Загружаем API-ключ из .env
load_dotenv()

api_key = os.getenv("OPENROUTER_API_KEY")


# Создание клиента OpenRouter
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=api_key
)


# Отправка синхронного запроса
response = client.chat.completions.create(
    model="qwen/qwen-2.5-7b-instruct",
    messages=[
        {
            "role": "user",
            "content": (
                "Какие тарифные планы подписки существуют "
                "у онлайн-кинотеатров? "
                "Перечисли типичные варианты."
            )
        }
    ]
)


# Вывод ответа модели
print("Ответ модели:")
print("-" * 50)

print(response.choices[0].message.content)