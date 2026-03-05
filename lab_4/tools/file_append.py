from pathlib import Path
from datetime import datetime
from pydantic import BaseModel, Field
from langchain.tools import tool

DATA_DIR = Path("agent_data")
DATA_DIR.mkdir(exist_ok=True)


class AppendArgs(BaseModel):
    filepath: str = Field(..., description="Имя файла внутри agent_data/")
    content: str = Field(..., description="Текст для записи")


@tool(args_schema=AppendArgs)
def append_to_file(filepath: str, content: str) -> str:
    """
    Добавляет текст в файл внутри agent_data с временной меткой.
    """
    file = DATA_DIR / Path(filepath).name
    stamp = datetime.now().strftime("[%d.%m.%Y %H:%M] ")

    with file.open("a", encoding="utf-8") as f:
        f.write(stamp + content.rstrip() + "\n")

    return f"Записано в {file.name}"
