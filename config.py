from pathlib import Path
import os
import sys
import webbrowser


PROJECT_ROOT = Path(__file__).resolve().parent

if sys.platform.startswith("win"):
    DATA_DIR = Path(os.environ.get("GHI_FORECAST_DATA_DIR", PROJECT_ROOT / "data")).expanduser().resolve()
    REPORTS_DIR = Path(os.environ.get("GHI_FORECAST_REPORTS_DIR", PROJECT_ROOT / "output")).expanduser().resolve()
    DOWNLOADS_DIR = Path(os.environ.get("GHI_FORECAST_DOWNLOADS_DIR", PROJECT_ROOT / "downloads")).expanduser().resolve()
else:
    DATA_DIR = Path(os.environ.get("GHI_FORECAST_DATA_DIR", r"/home/pi1522/PythonProjects/GHI_forecast_risk_RaspberryPi/data")).expanduser().resolve()
    REPORTS_DIR = Path(os.environ.get("GHI_FORECAST_REPORTS_DIR", r"/home/pi1522/PythonProjects/GHI_forecast_risk_RaspberryPi/output")).expanduser().resolve()
    DOWNLOADS_DIR = Path(os.environ.get("GHI_FORECAST_DOWNLOADS_DIR", r"/home/pi1522/Downloads")).expanduser().resolve()

SMTP_HOST = "smtp.gmail.com"
SMTP_PORT = 587
SMTP_USER = "patrik.tognina1999@gmail.com"
SMTP_PASSWORD = "vrwm vhfu doca jnpl"
EMAIL_FROM = "patrik.tognina1999@gmail.com"
EMAIL_TO = "patrik.tognina1999@gmail.com"

RISK_WINDOW = 0.1
QUANTILE = 0.95
MIN_SAMPLES = 5
GHI_THRESHOLD = 0
TOP_RISK_PENALTY_WEIGHT = 0.5
TOP_QUANTILE = 0.9
USE_RANK_FEATURES = True
NONNEGATIVE_WEIGHTS = True


DATA_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def data_path(filename):
    return DATA_DIR / filename


def script_path(filename):
    return PROJECT_ROOT / filename


def report_path(filename):
    return REPORTS_DIR / filename


def maybe_open_browser(path):
    value = os.environ.get("GHI_FORECAST_OPEN_BROWSER")
    if value is not None:
        should_open = value.strip().lower() in {"1", "true", "yes", "on"}
    else:
        should_open = sys.platform.startswith("win") or bool(os.environ.get("DISPLAY"))

    if should_open:
        webbrowser.open(Path(path).resolve().as_uri(), new=2)
