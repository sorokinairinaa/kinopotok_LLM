from transformers import AutoTokenizer


# Текст для анализа
text = (
    "Здравствуйте, у меня не работает воспроизведение фильма "
    "на телевизоре Samsung. Подписка оплачена, но при нажатии "
    "на кнопку Play экран остается черным. Перезагрузка приложения "
    "не помогла. Что делать?"
)


# Модели
models = {
    "Qwen2.5-7B-Instruct":
        "Qwen/Qwen2.5-7B-Instruct",

    "YandexGPT-5-Lite":
        "yandex/YandexGPT-5-Lite-8B-instruct"
}


for name, model_name in models.items():

    print("\n" + "=" * 70)
    print(name)
    print("=" * 70)


    try:
        # Загружаем токенизатор
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True
        )


        # Получаем токены
        tokens = tokenizer.tokenize(text)


        # Количество токенов
        token_count = len(tokens)


        print("\nКоличество токенов:")
        print(token_count)


        print("\nТокены:")
        for i, token in enumerate(tokens):
            print(
                i + 1,
                "→",
                repr(token)
            )


    except Exception as error:

        print(
            "\nОшибка загрузки модели:"
        )

        print(error)

'''
Результат выполнения:

Модель: Qwen/Qwen2.5-7B-Instruct
Количество входных токенов: 63

Модель: yandex/YandexGPT-5-Lite-8B-instruct
Количество входных токенов: 35


Сравнение:
Qwen использует на 28 токенов больше.

Разница:
(63 - 35) / 63 * 100 = 44.4%

Вывод:
YandexGPT-5-Lite-8B-instruct использует меньше токенов при обработке
русскоязычного текста, так как её токенизатор лучше адаптирован
для русского языка. Это может уменьшить стоимость обработки запросов
и ускорить генерацию ответа.
'''