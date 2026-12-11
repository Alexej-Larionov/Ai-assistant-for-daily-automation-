import json
from statistics import median
from time import perf_counter

from openai import OpenAIError

from main import MODEL, Generated, Generation, Note, client

blocks = [
    """### Заполнение заметки
Верни недостающие поля в JSON по схеме.
title — название темы до 11 слов.
summary — содержание в 1–2 предложениях.
importance — от 1 (низкая) до 10 (критическая).
category — категория по смыслу заметки.
deadline — дата напоминания YYYY-MM-DD или null.
deadline_time — время HH:MM или null.""",
    """### Правила
Сохраняй заданные значения. Не придумывай отсутствующие факты и даты.""",
    """### Сроки
Используй часовой пояс now. Если известна только дата, время равно null.
Считай относительные сроки от now. Через два часа после 23:30 — 01:30 следующего дня.""",
    """### Контекст
Ты ассистент базы знаний. В JSON now — момент отсчёта, note.message — текст,
note.metadata — заданные метаданные.""",
    """### Категории
Рабочие задачи — «работа», учебные — «учёба», покупки и бытовые дела — «личное».
Используй «другое», если ни одна из категорий не подходит.""",
]

changes = ["Короткая версия", "Сохранение полей", "Сроки", "Контекст", "Категории"]
now = "2026-12-09T23:30:00+03:00"

cases = [
    (
        Note(created_at=now, message="По работе: через два часа отправить отчёт руководителю. Важность 8 из 10."),
        {"category": "работа", "deadline": "2026-12-10", "deadline_time": "01:30", "importance": 8},
    ),
    (
        Note(created_at=now, message="Завтра сдать лабораторную работу в университете. Время не назначено."),
        {"category": "учёба", "deadline": "2026-12-10", "deadline_time": None},
    ),
    (
        Note(created_at=now, message="Купить продукты домой 13 декабря в 18:00. Важность 4 из 10."),
        {"category": "личное", "deadline": "2026-12-13", "deadline_time": "18:00", "importance": 4},
    ),
    (
        Note(created_at=now, message="Идея для личного дневника: записывать впечатления от прочитанных книг."),
        {"category": "личное", "deadline": None, "deadline_time": None},
    ),
    (
        Note(created_at=now, title="Встреча с командой", message="Рабочее совещание 12 декабря 2026 года в 10:00."),
        {"category": "работа", "deadline": "2026-12-12", "deadline_time": "10:00", "title": "Встреча с командой"},
    ),
    (
        Note(
            created_at=now,
            message=(
                "Сегодня созвонились с бэкендом по поводу падения прод-воркеров при пиковой нагрузке. "
                "Выяснили, что пул соединений к базе исчерпывается из-за долгих транзакций в модуле отчётов.\n\n"
                "Договорились, что я перепишу тяжёлый запрос на батчи и вынесу его в фоновую очередь. "
                "Нужно выкатить фикс на стейджинг в пятницу, 11 декабря, к 16:00. Критичность максимальная — 10 из 10."
            ),
        ),
        {"category": "работа", "deadline": "2026-12-11", "deadline_time": "16:00", "importance": 10},
    ),
    (
        Note(
            created_at=now,
            message=(
                "На семинаре по машинному обучению разобрали статью про разреженные автоэнкодеры "
                "и методы интерпретации внутренних представлений.\n\n"
                "Преподаватель попросил всех выбрать один датасет и повторить базовый эксперимент из третьей секции. "
                "Свой вариант темы нужно вписать в общую таблицу группы до 15 декабря, точное время не указано.\n\n"
                "Пожалуй, возьму данные по классификации текстов, там проще всего проверить гипотезу за выходные."
            ),
        ),
        {"category": "учёба", "deadline": "2026-12-15", "deadline_time": None},
    ),
    (
        Note(
            created_at=now,
            importance=3,
            message=(
                "В субботу утром нужно заехать в строительный гипермаркет и взять герметик для ванной, "
                "малярный скотч и пару запасных лампочек в коридор.\n\n"
                "После этого хочу заглянуть на рынок за овощами и фруктами на неделю, а заодно забрать "
                "посылку из пункта выдачи возле дома.\n\n"
                "Постараюсь управиться со всеми делами 12 декабря до 14:30, чтобы вечером спокойно отдохнуть."
            ),
        ),
        {"category": "личное", "deadline": "2026-12-12", "deadline_time": "14:30", "importance": 3},
    ),
    (
        Note(
            created_at=now,
            message=(
                "Заметка по итогам просмотра документального фильма про историю развития первых мейнфреймов "
                "и переход от перфокарт к интерактивным терминалам.\n\n"
                "Интересно, насколько сильно архитектура памяти того времени ограничивала дизайн компиляторов "
                "и заставляла инженеров экономить каждый байт.\n\n"
                "Никаких дедлайнов и задач здесь нет, просто любопытный факт для общего кругозора."
            ),
        ),
        {"category": "другое", "deadline": None, "deadline_time": None},
    ),
    (
        Note(
            created_at=now,
            title="Перенос релиза на январь",
            message=(
                "Обсудили с заказчиком текущую готовность интеграции с платёжным шлюзом. "
                "Из-за задержки сертификации на стороне банка мы не успеваем закрыть тестирование в этом месяце.\n\n"
                "Решили не рисковать стабильностью перед праздниками и перенести запуск. "
                "Финальную приёмку назначили на 14 января 2027 года в 11:00.\n\n"
                "Нужно обновить дорожную карту и предупредить поддержку. Важность ставлю 7 из 10."
            ),
        ),
        {
            "title": "Перенос релиза на январь",
            "category": "работа",
            "deadline": "2027-01-14",
            "deadline_time": "11:00",
            "importance": 7,
        },
    ),
]


def ask_model(llm, prompt: str, payload: dict, schema: dict, gen: Generation) -> tuple[str | None, int, float]:
    t0 = perf_counter()
    reply = llm.chat.completions.create(
        model=MODEL,
        temperature=gen.temperature,
        top_p=gen.top_p,
        max_tokens=gen.max_tokens,
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        response_format={"type": "json_schema", "json_schema": schema},
    )
    dt = perf_counter() - t0
    raw = reply.choices[0].message.content
    tokens = reply.usage.total_tokens if reply.usage else 0
    return raw, tokens, dt


RUNS = 5


def run():
    if client is None:
        raise SystemExit("Запусти LM Studio и загрузи модель из main.py.")

    llm = client.with_options(timeout=45, max_retries=0)
    gen = Generation()
    schema = {"name": "Generated", "strict": True, "schema": Generated.model_json_schema()}
    total_checks = sum(len(expected) for _, expected in cases) * RUNS

    print(f"Модель: {MODEL} | Повторов на кейс: {RUNS}\n")

    with open("prompt_ladder_log.jsonl", "w", encoding="utf-8", buffering=1) as log:
        for i, change in enumerate(changes):
            version = f"V{i}"
            prompt = "\n\n".join(blocks[: i + 1])

            times, tokens_list = [], []
            total_hits = 0

            for case_idx, (note, expected) in enumerate(cases, 1):
                payload = {"now": now, "note": note.model_dump(mode="json")}

                for run_idx in range(1, RUNS + 1):
                    try:
                        raw, tokens, dt = ask_model(llm, prompt, payload, schema, gen)
                        actual = Generated.model_validate_json(raw).model_dump() if raw else {}
                        error = None
                    except (OpenAIError, ValueError) as e:
                        raw, tokens, dt, actual, error = None, 0, 0.0, {}, str(e)

                    hits = sum(actual.get(k) == v for k, v in expected.items())
                    total_hits += hits
                    if error is None:
                        times.append(dt)
                        tokens_list.append(tokens)

                    log.write(json.dumps({
                        "version": version,
                        "case": case_idx,
                        "run": run_idx,
                        "hits": f"{hits}/{len(expected)}",
                        "seconds": round(dt, 2),
                        "tokens": tokens,
                        "response": raw,
                        "error": error,
                    }, ensure_ascii=False) + "\n")

            acc = 100 * total_hits / total_checks
            med_time = median(times) if times else 0.0
            med_tokens = median(tokens_list) if tokens_list else 0
            print(
                f"{version} ({change:<16}) | "
                f"Точность: {acc:5.1f}% ({total_hits}/{total_checks}) | "
                f"Время (med): {med_time:.2f}с | "
                f"Токены (med): {med_tokens:.0f}"
            )


if __name__ == "__main__":
    run()