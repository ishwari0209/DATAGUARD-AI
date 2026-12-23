from typing import Any, Callable, Dict, List, Optional, TypedDict


class AnalysisState(TypedDict, total=False):
    """Shared structured state orchestrated by the LangGraph Supervisor Agent."""

    run_id: int
    dataset_id: int
    filename: str
    file_type: str
    total_rows: int
    total_columns: int
    duplicate_columns: Optional[List[str]]
    composite_key_columns: Optional[List[str]]
    similarity_threshold: float
    anomaly_thresholds: Optional[Dict[str, Any]]
    validation_rules: Optional[Dict[str, Any]]
    dataset_version: str
    run_mode: str
    corrected_cells_history: List[Dict[str, Any]]
    parent_anomaly_keys: List[Dict[str, Any]]

    # Runtime reference key into the in-process DataFrame registry (keeps LangGraph state JSON-clean)
    df_key: str

    # Optional progress callback: fn(stage: str, agent_states: dict) -> None
    progress_callback_key: Optional[str]

    # Agent outputs
    missing_report: Dict[str, Any]
    duplicate_report: Dict[str, Any]
    invalid_report: Dict[str, Any]
    anomaly_report: Dict[str, Any]
    correction_suggestions: List[Dict[str, Any]]
    consistency_metrics: Dict[str, Any]
    quality_score: Dict[str, Any]
    column_quality: List[Dict[str, Any]]
    unified_report: Dict[str, Any]

    # Live per-agent execution states
    agent_states: Dict[str, Dict[str, Any]]
    findings: List[Dict[str, Any]]
    errors: List[str]
