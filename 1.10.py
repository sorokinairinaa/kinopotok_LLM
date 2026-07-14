from openai import OpenAI
from dotenv import load_dotenv
import os
import json


# Загружаем API-ключ
load_dotenv()

api_key = os.getenv("OPENROUTER_API_KEY")


# Клиент OpenRouter
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=api_key
)


# Описание инструмента в JSON Schema
tools = [
    {
        "type": "function",
        "function": {
            "name": "check_subscription_status",
            "description": "Проверяет информацию о подписке пользователя",
            "parameters": {
                "type": "object",
                "properties": {
                    "user_id": {
                        "type": "string",
                        "description": "ID пользователя"
                    }
                },
                "required": [
                    "user_id"
                ]
            }
        }
    }
]


# История сообщений
messages = [
    {
        "role": "user",
        "content":
        "Проверь мою подписку, мой ID - user_38291"
    }
]


try:

    # Первый запрос модели
    response = client.chat.completions.create(

        model="qwen/qwen-2.5-7b-instruct",

        messages=messages,

        tools=tools,

        tool_choice="auto"
    )


    message = response.choices[0].message


    print("Ответ модели:")
    print(message)


    # Если модель вызвала инструмент
    if message.tool_calls:


        tool_call = message.tool_calls[0]


        print("\nВызван инструмент:")
        print(tool_call.function.name)


        arguments = json.loads(
            tool_call.function.arguments
        )


        print("Аргументы:")
        print(arguments)


        # Имитация ответа базы данных
        tool_result = {
            "subscription_type": "Стандарт",
            "expires": "2025-06-15",
            "payment_status": "active",
            "auto_renewal": True
        }


        # Добавляем сообщения в историю
        messages.append(message)


        messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": json.dumps(tool_result)
            }
        )


        # Получаем финальный ответ
        final_response = client.chat.completions.create(

            model="qwen/qwen-2.5-7b-instruct",

            messages=messages
        )


        print("\nФинальный ответ пользователю:")
        print(
            final_response
            .choices[0]
            .message
            .content
        )


except Exception as error:

    print("Ошибка OpenRouter:")
    print(error)



'''
Результат выполнения:

Создан инструмент:
check_subscription_status

Инструмент принимает:
user_id (string)

Модель должна вернуть вызов функции,
а не обычный текстовый ответ.

После этого был смоделирован ответ базы данных:

{
"subscription_type": "Стандарт",
"expires": "2025-06-15",
"payment_status": "active",
"auto_renewal": true
}

После передачи результата инструмента модель
формирует финальный ответ пользователю.

OpenRouter вернул ошибку:
403 Access denied by security policy.
'''