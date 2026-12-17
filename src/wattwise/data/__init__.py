"""Data acquisition, loading, validation, preprocessing, and feature modules."""

from wattwise.data.download import (
    DATASET_CITATION,
    DATASET_LICENSE,
    DATASET_NAME,
    OFFICIAL_ZIP_URL,
    UCI_DATASET_ID,
    UCI_DATASET_PAGE,
    DatasetDownloadError,
    DownloadResult,
    download_uci_dataset,
    manual_download_instructions,
)
from wattwise.data.features import (
    DEFAULT_LAGS,
    DEFAULT_ROLLING_WINDOWS,
    add_calendar_features,
    build_forecasting_features,
    get_feature_columns,
)
from wattwise.data.loader import (
    RawHeaderInfo,
    find_raw_dataset_file,
    inspect_raw_header,
    load_raw_consumption,
)
from wattwise.data.preprocessing import (
    ChronologicalSplit,
    ClientPreprocessingStats,
    fit_client_scale_stats,
    preprocess_panel,
    preprocess_single_client,
    save_preprocessed_cache,
    select_stratified_cohort,
    split_chronological,
)
from wattwise.data.validation import (
    ValidationReport,
    save_validation_report,
    validate_consumption_dataframe,
)

__all__ = [
    "DATASET_CITATION",
    "DATASET_LICENSE",
    "DATASET_NAME",
    "DEFAULT_LAGS",
    "DEFAULT_ROLLING_WINDOWS",
    "OFFICIAL_ZIP_URL",
    "UCI_DATASET_ID",
    "UCI_DATASET_PAGE",
    "ChronologicalSplit",
    "ClientPreprocessingStats",
    "DatasetDownloadError",
    "DownloadResult",
    "RawHeaderInfo",
    "ValidationReport",
    "add_calendar_features",
    "build_forecasting_features",
    "download_uci_dataset",
    "find_raw_dataset_file",
    "fit_client_scale_stats",
    "get_feature_columns",
    "inspect_raw_header",
    "load_raw_consumption",
    "manual_download_instructions",
    "preprocess_panel",
    "preprocess_single_client",
    "save_preprocessed_cache",
    "save_validation_report",
    "select_stratified_cohort",
    "split_chronological",
    "validate_consumption_dataframe",
]
