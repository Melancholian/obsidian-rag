from core import Config
from ingestion import Loader

if __name__ == '__main__':
    cfg = Config.load()
    loader = Loader.from_cfg(cfg)
    loader.load()
