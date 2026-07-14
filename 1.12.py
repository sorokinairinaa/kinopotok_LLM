from transformers import AutoTokenizer, AutoModelForCausalLM
import time


model_name = "Vikhrmodels/QVikhr-3-4B-Instruction"


print("Загрузка модели...")


try:

    tokenizer = AutoTokenizer.from_pretrained(
        model_name
    )


    model = AutoModelForCausalLM.from_pretrained(
        model_name
    )


    print("Модель успешно загружена!")


    prompt = """
Пользователь спрашивает:
как отменить автопродление подписки
в мобильном приложении на iOS?

Составь пошаговую инструкцию.
"""


    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    )


    input_tokens = inputs["input_ids"].shape[1]


    start_time = time.time()


    output = model.generate(
        **inputs,
        max_new_tokens=200
    )


    end_time = time.time()


    output_tokens = (
        output.shape[1] - input_tokens
    )


    answer = tokenizer.decode(
        output[0],
        skip_special_tokens=True
    )


    print("\nОтвет модели:")
    print(answer)


    print("\nСтатистика:")
    print("Входных токенов:", input_tokens)
    print("Выходных токенов:", output_tokens)
    print(
        "Время генерации:",
        round(end_time - start_time, 2),
        "сек"
    )


except Exception as error:

    print("Ошибка:")
    print(error)



'''
Результат:

Запущена локальная LLM.

Получены:
- количество входных токенов;
- количество выходных токенов;
- время генерации.

'''
