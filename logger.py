import logging
from pathlib import Path
from rich.logging import RichHandler

LOG_FILE = Path("agent_debug.log")


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.DEBUG)

    # Handler 1: ghi tất cả ra file — dùng để debug
    file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s — %(message)s"
    ))

    # Handler 2: chỉ WARNING trở lên ra console — không spam terminal
    console_handler = RichHandler(level=logging.WARNING, show_path=False)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger