from openai import OpenAI
from dotenv import load_dotenv
import os


# Загружаем ключ
load_dotenv()

api_key = os.getenv("OPENROUTER_API_KEY")


# Клиент OpenRouter
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=api_key
)


# Один и тот же запрос
prompt = """
Порекомендуй пользователю 3 фильма для вечернего просмотра
в жанре научная фантастика.
Добавь краткое описание каждого.
"""


# Наборы параметров для экспериментов
experiments = [
    {
        "name": "Низкая температура",
        "temperature": 0.1,
        "top_p": 0.95,
        "repetition_penalty": 1.0
    },

    {
        "name": "Средняя температура",
        "temperature": 0.7,
        "top_p": 0.5,
        "repetition_penalty": 1.3
    },

    {
        "name": "Высокая температура",
        "temperature": 1.5,
        "top_p": 0.95,
        "repetition_penalty": 1.8
    }
]


# Запуск экспериментов
for experiment in experiments:

    print("\n" + "=" * 70)
    print(experiment["name"])
    print("Параметры:")
    print(experiment)


    try:

        response = client.chat.completions.create(
            model="qwen/qwen-2.5-7b-instruct",

            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],

            temperature=experiment["temperature"],
            top_p=experiment["top_p"],

            # OpenRouter передает этот параметр некоторым моделям
            extra_body={
                "repetition_penalty":
                experiment["repetition_penalty"]
            }
        )


        answer = response.choices[0].message.content


        print("\nОтвет модели:")
        print(answer)


    except Exception as error:

        print("\nОшибка OpenRouter:")
        print(error)



'''
Результат выполнения:

Были проведены эксперименты с разными параметрами сэмплирования:

1. temperature=0.1
Ответы более стабильные и предсказуемые.
Модель выбирает наиболее вероятные варианты.

2. temperature=0.7
Ответы становятся более разнообразными.
Баланс между точностью и креативностью.

3. temperature=1.5
Ответы более креативные, но могут содержать менее
предсказуемые рекомендации.

top_p влияет на количество рассматриваемых вариантов токенов.

repetition_penalty уменьшает вероятность повторения
одинаковых фраз.

OpenRouter вернул ошибку:
403 Access denied by security policy.
'''