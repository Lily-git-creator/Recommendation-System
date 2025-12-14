# feature_engineer/distribution.py
import numpy as np
import pandas as pd
from .utils import normalize_columns

class DistributionReference:
    def __init__(self):
        self.gap_ref_values = np.array([], dtype=np.float32)
        self.gap_ref_len = 0
        self.words_ref_values = np.array([], dtype=np.float32)
        self.words_ref_len = 0

    def build_gap_reference(self, click_log_df: pd.DataFrame):
        df = normalize_columns(click_log_df)
        df_sorted = df.sort_values(['user_id', 'click_timestamp'])
        df_sorted['gap'] = df_sorted.groupby('user_id')['click_timestamp'].diff() / (1000 * 60.0)

        valid = df_sorted[df_sorted['gap'].notna() & (df_sorted['gap'] >= 0)]
        stats = valid.groupby('user_id')['gap'].agg(['sum', 'min', 'max', 'count'])

        mask = stats['count'] >= 3
        raw = (stats.loc[mask, 'sum'] - stats.loc[mask, 'min'] - stats.loc[mask, 'max']) / (stats.loc[mask, 'count'] - 2)

        self.gap_ref_values = np.sort(raw.values.astype(np.float32))
        self.gap_ref_len = len(self.gap_ref_values)

    def build_words_reference(self, articles_info_df: pd.DataFrame):
        if "words_count" not in articles_info_df.columns:
            self.words_ref_values = np.array([], dtype=np.float32)
            self.words_ref_len = 0
            return
        arr = articles_info_df["words_count"].dropna().values.astype(np.float32)
        self.words_ref_values = np.sort(arr)
        self.words_ref_len = len(self.words_ref_values)

    @staticmethod
    def rank(value, ref_sorted_arr, ref_len) -> float:
        if ref_len == 0 or (isinstance(value, float) and np.isnan(value)):
            return 0.5
        idx = np.searchsorted(ref_sorted_arr, value, side='right')
        return float(idx / ref_len)
