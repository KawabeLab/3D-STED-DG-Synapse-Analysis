import os
import re
from pathlib import Path
import logging
from typing import Any
import pandas as pd

logger = logging.getLogger()

def _to_windows_long_path(path_like: Any) -> str:
    """Return a Windows extended-length path string when needed."""
    path_str = str(path_like)
    if os.name != 'nt':
        return path_str
    if not path_str:
        return path_str
    s = os.path.normpath(path_str)
    if s.startswith('\\\\?\\') or s.startswith('\\\\.\\'):
        return s
    if s.startswith('\\\\'):
        return '\\\\?\\UNC\\' + s.lstrip('\\')
    if os.path.isabs(s):
        return '\\\\?\\' + s
    return s

def _sanitize_path_text(text: str) -> str:
    """Clean and normalize a user-entered path string."""
    if text is None:
        return ""
    s = text.strip()
    if len(s) >= 2 and s[0] in ('"') and s[-1] in ('"'):
        s = s[1:-1].strip()
    s = os.path.expanduser(os.path.expandvars(s))
    return _to_windows_long_path(s)


def _tokenize_for_sort(text: str):
    """Tokenize text into sortable numeric and text segments."""
    parts = re.findall(r'\d+|[^\d]+', str(text))
    out = []
    for part in parts:
        if part.isdigit():
            out.append((0, int(part)))
        else:
            out.append((1, part.lower()))
    return tuple(out)

def _sample_id_from_name(name: str):
    """Extract a sortable sample identifier from a file name."""
    m = re.match(r'^([^_]+)_([^_]+)', name)
    if m:
        return m.group(1), m.group(2)
    return name, ""

def _file_sort_key(path_like: Any):
    """Build a natural-sort key for file paths."""
    name = Path(str(path_like)).name
    indiv, sample = _sample_id_from_name(name)
    return (_tokenize_for_sort(indiv), _tokenize_for_sort(sample), name.lower())

def _n_n_from_colname(s:str):
    """Extract the leading two underscore-separated tokens from a column name."""
    m = re.match(r'^([^_]+)_([^_]+)', s)
    if m:
        return m.group(1), m.group(2)
    return s, ""

def _count_col_sort_key(s:str):
    """Build a natural-sort key for count summary columns."""
    indiv, sample = _n_n_from_colname(s)
    return (_tokenize_for_sort(indiv), _tokenize_for_sort(sample), s.lower())


def sort_columns_order(df: pd.DataFrame) -> pd.DataFrame:
    """Reorder export columns."""
    cols = list(df.columns)

    def _is_ch(col, ch):
        """Return whether a column name is channel-specific."""
        return isinstance(col, str) and col.startswith(f"{ch} ")
    def _is_objname(col):
        """Return whether a column name stores an object name."""
        return isinstance(col, str) and re.search(r'object\s*name', col, flags=re.IGNORECASE) is not None

    dist_cols = [c for c in cols if isinstance(c, str) and c.lower() == "distance"]
    src_cols = [c for c in cols if isinstance(c, str) and c.lower() == "source_file"]

    ch1_cols = [c for c in cols if _is_ch(c, "Ch1")]
    ch1_obj = [c for c in ch1_cols if _is_objname(c)]
    ch1_others = sorted([c for c in ch1_cols if c not in ch1_obj], key=lambda x: x.lower())

    ch2_cols = [c for c in cols if _is_ch(c, "Ch2")]
    ch2_obj = [c for c in ch2_cols if _is_objname(c)]
    ch2_others = sorted([c for c in ch2_cols if c not in ch2_obj], key=lambda x: x.lower())

    known = set(ch1_obj + ch1_others + ch2_obj + ch2_others + dist_cols + src_cols)
    others = [c for c in cols if c not in known]

    final_order = ch1_obj + ch1_others + ch2_obj + ch2_others + others + dist_cols + src_cols

    seen = set()
    ordered_unique = []
    for c in final_order:
        if c not in seen and c in cols:
            ordered_unique.append(c)
            seen.add(c)
    for c in cols:
        if c not in seen:
            ordered_unique.append(c)
            seen.add(c)

    try:
        return df.loc[:, ordered_unique]
    except Exception:
        logger.exception("Failed to reorder columns")
        return df

class WarningTrackerHandler(logging.Handler):
    def __init__(self):
        """Initialize a handler that records whether warnings were emitted."""
        super().__init__()
        self.has_warning_or_above = False

    def emit(self, record):
        """Mark the handler when a warning-or-higher log record is emitted."""
        if record.levelno >= logging.WARNING:
            self.has_warning_or_above = True
    
def setup_logging(log_file: Path|str):
    """Configure root logging with file, console, and warning tracking handlers."""
    log_file = Path(log_file)
    if logger.hasHandlers():
        logger.handlers.clear()

    logger.propagate = False

    log_file.parent.mkdir(parents=True, exist_ok=True)

    logger.setLevel(logging.DEBUG)

    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter("%(levelname)s - %(message)s"))

    tracker = WarningTrackerHandler()

    logger.addHandler(fh)
    logger.addHandler(ch)
    logger.addHandler(tracker)

def alert_warning():
    """Log whether any warning-or-higher records were seen during execution."""
    if any((isinstance(handler, WarningTrackerHandler) and handler.has_warning_or_above) for handler in logging.root.handlers):
        logger.warning("There is at least one WARNING or above log. Please check the log above.")
    else:
        logger.info("There are no WARNING logs!")
