import logging
import colorlog

def setup_logging():
    handler = colorlog.StreamHandler()

    handler.setFormatter(colorlog.ColoredFormatter(
        "%(log_color)s%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        log_colors={
            "DEBUG": "white",
            "INFO": "green",
            "WARNING": "yellow",
            "ERROR": "red",
            "CRITICAL": "bold_red",
        }
    ))

    logger = logging.getLogger()  # root logger
    logger.handlers.clear()       # важно: убираем дубли
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)