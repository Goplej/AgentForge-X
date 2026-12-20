# AgentForge-X

Небольшой Python-фреймворк для создания агентов с инструментами (tool calling).
**Без внешних зависимостей** в ядре — только стандартная библиотека. Работает
локально через Ollama, а также с любым OpenAI-совместимым API.

[English version](README.md)

## Что внутри

- **Ноль зависимостей** — ядро на `urllib`, `json`, `ast`. Нечего обновлять и нечего ломать.
- **Провайдеры** — Ollama (по умолчанию), OpenAI-совместимые серверы, и офлайн-провайдер для тестов.
- **Безопасные инструменты** — схема генерируется из аннотаций типов, ошибка инструмента
  возвращается модели, а файловые инструменты ограничены рабочей папкой (выход через `..` и симлинки запрещён).
- **Тестируемость** — `ScriptedProvider` воспроизводит точный сценарий диалога:
  178 тестов проходят без сети, без модели и без API-ключа.
- **Трассировка** — каждый запуск можно записать в JSONL; ключи вида `api_key`/`token` вырезаются.

## Быстрый старт

```bash
python -m pip install -e .
ollama pull llama3.1
agentforge-x doctor
agentforge-x run "Сколько будет (2 + 3) * 4 ** 2? Используй инструмент calculator."
```

Без модели (офлайн-демо):

```bash
agentforge-x run "привет" --provider fake
```

## Как библиотека

```python
from agentforge_x import Agent, OllamaProvider, ToolRegistry

registry = ToolRegistry()


@registry.tool()
def word_count(text: str) -> dict:
    "Посчитать слова и символы в тексте."
    return {"words": len(text.split()), "characters": len(text)}


agent = Agent(provider=OllamaProvider(model="llama3.1"), tools=registry)
print(agent.run("Сколько слов в: the quick brown fox?").answer)
```

Схема инструмента для модели строится из type hints и docstring — дублировать её вручную не нужно.

## CLI

| Команда | Назначение |
| --- | --- |
| `agentforge-x run "запрос"` | Один запрос — один ответ (`--json` для машинного вывода). |
| `agentforge-x chat` | Интерактивный диалог с сохранением истории. |
| `agentforge-x tools` | Показать инструменты и их сигнатуры. |
| `agentforge-x doctor` | Проверить конфигурацию и доступность провайдера. |
| `agentforge-x init` | Создать `.agentforge.toml` и `.env.example`. |

## Конфигурация

Приоритет: **флаги CLI → переменные окружения → файл конфигурации → значения по умолчанию**.
Неизвестные ключи в файле считаются ошибкой — опечатка не пройдёт молча.

```toml
provider = "ollama"     # ollama | openai | fake
model = "llama3.1"
max_steps = 8
temperature = 0.2
workspace_root = "."
```

Переменные окружения: `AGENTFORGE_PROVIDER`, `AGENTFORGE_MODEL`,
`AGENTFORGE_API_KEY` и т. д. Секреты держите в `.env` — он в `.gitignore`.

## Тесты

```bash
python -m pip install -e ".[dev]"
python -m unittest discover -s tests -v
ruff check .
```

## Лицензия

MIT — см. [LICENSE](LICENSE). Подробности и архитектура — в [docs/architecture.md](docs/architecture.md).
