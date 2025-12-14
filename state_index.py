# feature_engineer/state_index.py
import numpy as np
import pandas as pd
from utils import normalize_columns

class StateIndex:
    def __init__(self, emb_recent_k: int):
        self.emb_recent_k = int(emb_recent_k)
        self.user_latest_map = {}
        self.user_hist_numpy = {}

    def build(self, df: pd.DataFrame, article_static_map: dict):
        df = normalize_columns(df)

        df = df.sort_values('click_timestamp')

        for uid, group in df.groupby('user_id'):
            ts_arr = group['click_timestamp'].values.astype(np.int64)
            art_arr = group['article_id'].values.astype(np.int64)
            if 'category_id' in group.columns:
                cats_arr = group['category_id'].values.astype(np.int32)
            else:
                cats_arr = np.array([article_static_map.get(int(aid), {}).get('category_id', -1) for aid in art_arr], dtype=np.int32)

            gaps = np.diff(ts_arr, prepend=ts_arr[0]) / (1000 * 60.0)
            gaps[0] = 0

            n = len(ts_arr)
            hist_cnts = np.arange(1, n + 1, dtype=np.int32)

            valid_g_arr = gaps[1:]
            if len(valid_g_arr) > 0:
                g_sum = float(np.sum(valid_g_arr))
                g_min = float(np.min(valid_g_arr))
                g_max = float(np.max(valid_g_arr))
                g_cnt = int(len(valid_g_arr))
            else:
                g_sum, g_min, g_max, g_cnt = 0.0, 999999.0, -1.0, 0

            self.user_latest_map[int(uid)] = {
                'last_ts': int(ts_arr[-1]),
                'last_cat': int(cats_arr[-1]),
                'last_article': int(art_arr[-1]),
                'hist_count': int(n),
                'gap_sum': g_sum,
                'gap_min': g_min,
                'gap_max': g_max,
                'gap_cnt': g_cnt
            }

            # 历史快照数组
            gap_cnt_arr = np.arange(n, dtype=np.int32)
            gap_sum_arr = np.cumsum(gaps).astype(np.float32)

            INF = np.float32(1e9)
            valid = gaps.astype(np.float32).copy(); valid[0] = INF
            gap_min_arr = np.minimum.accumulate(valid); gap_min_arr[0] = INF

            valid2 = gaps.astype(np.float32).copy(); valid2[0] = -INF
            gap_max_arr = np.maximum.accumulate(valid2); gap_max_arr[0] = -INF

            self.user_hist_numpy[int(uid)] = (
                ts_arr, hist_cnts, cats_arr, art_arr,
                gap_sum_arr, gap_min_arr, gap_max_arr, gap_cnt_arr
            )

    def lookup_user_state(self, user_id: int, query_timestamp: int):
        uid = int(user_id)
        if uid in self.user_latest_map:
            latest = self.user_latest_map[uid]
            if query_timestamp >= latest['last_ts']:
                return latest

        if uid in self.user_hist_numpy:
            return self._search_history_numpy(uid, query_timestamp)

        return None

    def _search_history_numpy(self, user_id: int, timestamp: int):
        ts_arr, hist_cnts, cat_arr, art_arr, gap_sum_arr, gap_min_arr, gap_max_arr, gap_cnt_arr = self.user_hist_numpy[user_id]
        idx = np.searchsorted(ts_arr, timestamp, side='left') - 1
        if idx < 0:
            return None
        return {
            'hist_count': int(hist_cnts[idx]),
            'last_cat': int(cat_arr[idx]),
            'last_article': int(art_arr[idx]),
            'hist_idx': int(idx),
            'gap_cnt': int(gap_cnt_arr[idx]),
            'gap_sum': float(gap_sum_arr[idx]),
            'gap_min': float(gap_min_arr[idx]) if gap_cnt_arr[idx] > 0 else 0.0,
            'gap_max': float(gap_max_arr[idx]) if gap_cnt_arr[idx] > 0 else 0.0,
        }

    def get_recent_articles(self, user_id: int, query_timestamp: int) -> np.ndarray:
        uid = int(user_id)
        if uid not in self.user_hist_numpy:
            return np.array([], dtype=np.int64)
        ts_arr = self.user_hist_numpy[uid][0]
        art_arr = self.user_hist_numpy[uid][3]
        idx = np.searchsorted(ts_arr, query_timestamp, side='right') - 1
        if idx < 0:
            return np.array([], dtype=np.int64)
        k = self.emb_recent_k
        start = max(0, idx - k + 1)
        return art_arr[start:idx + 1]
