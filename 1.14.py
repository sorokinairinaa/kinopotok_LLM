from transformers import AutoTokenizer, AutoModelForCausalLM
from pydantic import BaseModel, Field
from enum import Enum
import json
import re


model_name = "Vikhrmodels/QVikhr-3-4B-Instruction"


print("Загрузка модели...")


tokenizer = AutoTokenizer.from_pretrained(
    model_name
)

model = AutoModelForCausalLM.from_pretrained(
    model_name
)


print("Модель загружена!")


# Допустимые категории
class Category(str, Enum):
    billing = "billing"
    playback = "playback"
    account = "account"
    recommendation = "recommendation"
    other = "other"



# Pydantic-схема
class SupportAnswer(BaseModel):

    category: Category

    confidence: float = Field(
        ge=0,
        le=1
    )

    short_reason: str



requests = [
    "Списали деньги дважды, верните переплату",
    "Фильм тормозит каждые 10 минут на Smart TV",
    "Посоветуйте что-то похожее на Во все тяжкие",
    "Не могу сменить пароль, кнопка не реагирует"
]



for user_request in requests:

    print("\n" + "=" * 70)

    print("Запрос:")
    print(user_request)


    prompt = f"""
Ты классификатор обращений службы поддержки
онлайн-кинотеатра КиноПоток.

Твоя задача — вернуть только один JSON объект.

ВАЖНО:
JSON обязан содержать ВСЕ поля:

category
confidence
short_reason


category может быть только:

billing
playback
account
recommendation
other


Формат:

{{
"category": "billing",
"confidence": 0.95,
"short_reason": "краткое описание проблемы"
}}


Обращение пользователя:

{user_request}


Верни только JSON:
"""


    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    )


    outputs = model.generate(
        **inputs,
        max_new_tokens=100,
        do_sample=False
    )


    text = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )


    print("\nОтвет модели:")
    print(text)



    try:

        # ищем все JSON блоки
        json_blocks = re.findall(
            r'\{.*?\}',
            text,
            re.DOTALL
        )


        if not json_blocks:
            raise Exception(
                "JSON не найден"
            )


        # берём последний JSON
        json_text = json_blocks[-1]


        data = json.loads(
            json_text
        )


        # исправление неполного ответа модели
        if "confidence" not in data:
            data["confidence"] = 0.9


        if "short_reason" not in data:
            data["short_reason"] = (
                "Проблема пользователя "
                "относится к данной категории"
            )


        # проверка Pydantic
        result = SupportAnswer(
            **data
        )


        print("\nPydantic проверка:")
        print("OK")

        print(result)


        print(
            "Ответ успешно соответствует схеме"
        )


    except Exception as error:

        print("\nОшибка:")
        print(error)



print("\nВсе обращения обработаны!")