import logging
from datetime import datetime
from pathlib import Path

FORMAT='%(asctime)s | %(levelname)-8s | %(name)s | %(message)s'

NOISY_LOGGERS = (
    'httpx', 'httpcore', 'urllib3', 'huggingface_hub', 'sentence_transformers',
    'FlagEmbedding', 'fsspec', 'filelock', 'lancedb',
)

def setup_logging(
    log_dir: str | Path = 'logs/',
) -> Path:
    log_dir = Path(log_dir).expanduser()
    log_dir.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    log_path = log_dir / f'obs-rag_{stamp}.log'

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(FORMAT)

    file_handler = logging.FileHandler(log_path, encoding='utf-8')
    file_handler.setLevel('DEBUG')
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler()
    console_handler.setLevel('INFO')
    console_handler.setFormatter(formatter)

    root.addHandler(file_handler)
    root.addHandler(console_handler)

    for name in NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)

    return log_path

    # for name in noisy:
    #     logging.getLogger(name).setLevel(logging.WARNING)
    #
    # if keep is not None:
    #     _prune_old_logs(log_dir, keep)
    #
    # return log_path


