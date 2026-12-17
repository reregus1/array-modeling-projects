"""Вспомогательные утилиты для управления чеклистом прогресса в README.md."""

import re


def mark_task_done(task_number: int, readme_path: str = "README.md") -> bool:
    """Отмечает выполненное задание галочкой ✅ в таблице прогресса README.md."""
    with open(readme_path, "r", encoding="utf-8") as f:
        content = f.read()

    pattern = rf"^(\|\s*{task_number}\s*\|[^\n]+\|)[^|\n]+(\|\s*)$"
    updated, count = re.subn(pattern, r"\1 ✅ \2", content, flags=re.MULTILINE)

    if count > 0:
        with open(readme_path, "w", encoding="utf-8") as f:
            f.write(updated)
        print(f"✅ Задание {task_number} отмечено в {readme_path}!")
        return True

    print(f"ℹ️ Задание {task_number} уже отмечено или не найдено.")
    return False
