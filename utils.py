# feature_engineer/utils.py
import pandas as pd

def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "click_article_id" in df.columns:
        df.rename(columns={"click_article_id": "article_id"}, inplace=True)
    if "timestamp" in df.columns and "click_timestamp" not in df.columns:
        df.rename(columns={"timestamp": "click_timestamp"}, inplace=True)
    return df
