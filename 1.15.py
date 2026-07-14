from transformers import AutoTokenizer, AutoModelForCausalLM
import torch


model_name = "Vikhrmodels/QVikhr-3-4B-Instruction"


print("Загрузка модели...")


tokenizer = AutoTokenizer.from_pretrained(
    model_name
)

model = AutoModelForCausalLM.from_pretrained(
    model_name
)


print("Модель загружена!")


prompt = """
Ты ассистент службы поддержки онлайн-кинотеатра КиноПоток.

Пользователь сообщает:
Фильм постоянно зависает при просмотре.

Дай краткую инструкцию решения проблемы.
"""



parameters = [

    {
        "name": "Низкая температура",
        "temperature": 0.1,
        "top_p": 0.9
    },

    {
        "name": "Средняя температура",
        "temperature": 0.7,
        "top_p": 0.9
    },

    {
        "name": "Высокая температура",
        "temperature": 1.2,
        "top_p": 0.95
    }

]



inputs = tokenizer(
    prompt,
    return_tensors="pt"
)



for param in parameters:

    print("\n" + "=" * 70)

    print(param["name"])

    print(
        "Параметры:",
        param
    )


    with torch.no_grad():

        output = model.generate(

            **inputs,

            max_new_tokens=150,

            do_sample=True,

            temperature=param["temperature"],

            top_p=param["top_p"]

        )


    answer = tokenizer.decode(
        output[0],
        skip_special_tokens=True
    )


    print("\nОтвет модели:")

    print(answer)
