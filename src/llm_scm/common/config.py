from dataclasses import dataclass
from typing import Optional


@dataclass(slots=True)
class PipelineConfig:
    chunk_target_chars: int = 8000
    chunk_overlap_chars: int = 800
    filter_runs: int = 2
    extract_runs: int = 1
    min_split_chars: int = 2000
    llm_retry_once: bool = True
    llm_max_retries: int = 6
    llm_backoff_base_seconds: float = 1.0
    llm_backoff_max_seconds: float = 20.0
    filter_temperature: float = 0.1
    extract_temperature: float = 0.1
    consensus_temperature: float = 0.1
    max_tokens: Optional[int] = None
