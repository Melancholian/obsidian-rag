from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    obsidian_path: Path
    lance_uri: Path
    lance_table: str
    graphml_path: Path
    loader_batch_size: int  # May be another batch_size settings
    llm_url: str
    api_key: str
    model: str
    temperature: float
    max_tokens: int

    @classmethod
    def load(cls, config_path: str | Path = "config.toml") -> Config:
        with open(config_path, "rb") as f:
            config = tomllib.load(f)

        raw_values = {
            "obsidian_path": config.get("obsidian", {}).get("obsidian_path"),
            "loader_batch_size": config.get("loader", {}).get("batch_size"),
            "lance_uri": config.get("lance", {}).get("lance_uri"),
            "lance_table": config.get("lance", {}).get("lance_table"),
            "graphml_path": config.get("graph", {}).get("graphml_path"),
            "llm_url": config.get("llm", {}).get("llm_url"),
            "api_key": config.get("llm", {}).get("api_key"),
            "model": config.get("llm", {}).get("model"),
            "temparature": config.get("llm", {}).get("temperature"),
            "max_tokens": config.get("llm", {}).get("max_tokens"),
        }
        missing_fields = [
            field for field, value in raw_values.items() if value is None
        ]
        if missing_fields:
            raise ValueError(
                f"Missing fields in configuration file: \
                    {', '.join(missing_fields)}"
            )

        return cls(
            obsidian_path=Path(raw_values["obsidian_path"]).expanduser(),
            lance_uri=Path(raw_values["lance_uri"]).expanduser(),
            lance_table=raw_values["lance_table"],
            graphml_path=Path(raw_values["graphml_path"]).expanduser(),
            loader_batch_size=int(raw_values["loader_batch_size"]),
            llm_url=raw_values["llm_url"],
            api_key=raw_values["api_key"],
            model=raw_values["model"],
            temperature=float(raw_values["temparature"]),
            max_tokens=int(raw_values["max_tokens"]),
        )
