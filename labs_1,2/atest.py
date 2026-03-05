from gigachat import GigaChat

with GigaChat(
        credentials="YTViNDBiOGUtNzE2MS00MmQ1LWE5NmYtZjEzOWYwZjQzZjAxOmU3MTQzOGYxLTc4ZWMtNDFkZS05MzkzLWIxNDQ4NThmMThkOQ==",
        ca_bundle_file="X:/Сertificates/russian_trusted_root_ca.cer",
        model='Gigachat-2-Max',
        scope='GIGACHAT_API_B2B'
) as giga:
    response = giga.chat(
"Напиши заключение (1–2 предложения) к эссе на тему «Почему проверка у человека остаётся золотым правилом». Начни со слов «Таким образом, …». Не добавляй новые аргументы, просто подведи итог.")
print(response.choices[0].message.content)
print(response)

# 2-Pro модель, ключ: OThhZGViNTgtN2E0Mi00YmExLTgzMTctM2YwNjFmNGI0NzNkOmM2YzYzMGJlLTczMGQtNDk3MC04MjRlLWQwZjBkZWRkM2U5Mg==
# 2-Max модель, ключ: YTViNDBiOGUtNzE2MS00MmQ1LWE5NmYtZjEzOWYwZjQzZjAxOmU3MTQzOGYxLTc4ZWMtNDFkZS05MzkzLWIxNDQ4NThmMThkOQ==
