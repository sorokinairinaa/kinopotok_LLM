from transformers import AutoTokenizer, AutoModelForCausalLM
import torch


model_name = "Vikhrmodels/QVikhr-3-4B-Instruction"


print("Загрузка модели...")


# Загрузка токенизатора
tokenizer = AutoTokenizer.from_pretrained(
    model_name
)


# Загрузка модели
model = AutoModelForCausalLM.from_pretrained(
    model_name
)


print("Модель загружена!")


prompt = """
Кратко опиши преимущества подписки Премиум
в трех предложениях.
"""


inputs = tokenizer(
    prompt,
    return_tensors="pt"
)


print("\nГенерация с Beam Search...\n")


# Beam Search
outputs = model.generate(

    **inputs,

    max_new_tokens=100,

    num_beams=4,

    num_return_sequences=4,

    do_sample=False,

    early_stopping=True
)


print("=" * 70)
print("Сгенерированные гипотезы:")
print("=" * 70)


for i, output in enumerate(outputs):

    result = tokenizer.decode(
        output,
        skip_special_tokens=True
    )

    print("\nГипотеза", i + 1)
    print("-" * 50)
    print(result)



'''
Результат выполнения:

Использован алгоритм Beam Search.

Параметры:

num_beams = 4

num_return_sequences = 4


Модель сформировала 4 возможные гипотезы ответа.

Гипотезы сравниваются между собой по полноте
и формулировкам.
'''
