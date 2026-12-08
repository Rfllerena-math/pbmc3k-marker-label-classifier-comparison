"""File logging for command-line experiment runs."""

import logging
import tempfile
from contextlib import contextmanager
from datetime import datetime


@contextmanager
def log_run(output_dir, name):
    """Create a unique log for a run and record failures before re-raising."""
    log_dir = output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{name}-{datetime.now():%Y%m%d-%H%M%S}-"
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", prefix=prefix, suffix=".log",
        dir=log_dir, delete=False,
    ) as log_file:
        handler = logging.StreamHandler(log_file)
        handler.setFormatter(logging.Formatter(
            "%(asctime)s %(levelname)s: %(message)s"
        ))
        root = logging.getLogger()
        previous_level = root.level
        root.setLevel(logging.INFO)
        root.addHandler(handler)
        try:
            logging.info("Starting %s; log file: %s", name, log_file.name)
            yield
            logging.info("Completed %s", name)
        except Exception:
            logging.exception("Failed %s", name)
            raise
        finally:
            root.removeHandler(handler)
            root.setLevel(previous_level)
            handler.close()
