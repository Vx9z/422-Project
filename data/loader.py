"""Load the raw survey CSV into a pandas DataFrame."""
import pandas as pd

from config import DATA_PATH


def load_data(path=DATA_PATH) -> pd.DataFrame:
    """Read the CSV (BOM-safe) and return the DataFrame."""
    return pd.read_csv(path, encoding="utf-8-sig")
