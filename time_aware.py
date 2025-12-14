# feature_engineer/time_aware.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from .utils import normalize_columns


@dataclass
class TimeAwareStats:
    """
    对时间敏感的统计索引：
    对每样本，只使用在它之前的数据（click_timestamp < query_timestamp）。
    - user_click_cat_ratio: 用户在候选文章类别上的历史点击占比（点击=label==1）
    - region_avg_ctr: 候选样本地区的历史 CTR（mean(label)）
    - article_hist_ctr: 候选文章的历史 CTR（mean(label)）
    - article_total_clicks: 候选文章历史总点击次数（sum(label==1)）
    """

    user_pos_click_hist: Dict[int, Tuple[np.ndarray, np.ndarray]] = None  # uid -> (ts_pos, cat_pos)
    region_hist_map: Dict[Any, Tuple[np.ndarray, np.ndarray]] = None      # region -> (ts_arr, cumsum_label)
    article_hist_map: Dict[int, Tuple[np.ndarray, np.ndarray]] = None     # aid -> (ts_arr, cumsum_label)
    global_ctr: float = 0.0

    def build(self, df: pd.DataFrame) -> None:
        self.user_pos_click_hist = {}
        self.region_hist_map = {}
        self.article_hist_map = {}

        df2 = normalize_columns(df)
        if df2 is None or df2.empty:
            self.global_ctr = 0.0
            return

        if "click_timestamp" not in df2.columns:
            raise ValueError("click_log_df missing required column: click_timestamp")

        # 初始化时没有 label ，全部视为 1
        if "label" not in df2.columns:
            df2 = df2.copy()
            df2["label"] = 1

        # 全局click rate
        try:
            self.global_ctr = float(df2["label"].mean())
        except Exception:
            self.global_ctr = 0.0

        # -------- self.user_pos_click_hist：后续用于 计算用户category 点击占比 --------
        # # user_id -> (timestamp_pos, category_pos)
        if "user_id" in df2.columns and "category_id" in df2.columns:
            pos_df = df2[df2["label"] == 1]
            if not pos_df.empty:
                pos_df = pos_df.sort_values(["user_id", "click_timestamp"])
                for uid, group in pos_df.groupby("user_id", sort=False):
                    timestamp_pos = group["click_timestamp"].values.astype(np.int64)
                    cat_pos = group["category_id"].values.astype(np.int32)
                    self.user_pos_click_hist[int(uid)] = (timestamp_pos, cat_pos)

        # -------- 地区的历史点击总数 --------
        # region -> (timestamp_arr, cumsum_label)
        if "click_region" in df2.columns:
            reg_df = df2[["click_region", "click_timestamp", "label"]].dropna(subset=["click_region"])
            if not reg_df.empty:
                reg_df = reg_df.sort_values(["click_region", "click_timestamp"])
                for region, group in reg_df.groupby("click_region", sort=False):
                    ts_arr = group["click_timestamp"].values.astype(np.int64)
                    lab_arr = group["label"].values.astype(np.float32)
                    cumsum = np.cumsum(lab_arr)
                    self.region_hist_map[region] = (ts_arr, cumsum)

        # -------- 文章历史总点击次数 --------
        # # article_id -> (ts_arr, cumsum_label)
        if "article_id" in df2.columns:
            art_df = df2[["article_id", "click_timestamp", "label"]]
            if not art_df.empty:
                art_df = art_df.sort_values(["article_id", "click_timestamp"])
                for aid, group in art_df.groupby("article_id", sort=False):
                    ts_arr = group["click_timestamp"].values.astype(np.int64)
                    lab_arr = group["label"].values.astype(np.float32)
                    cumsum = np.cumsum(lab_arr)
                    self.article_hist_map[int(aid)] = (ts_arr, cumsum)

    def user_click_cat_ratio(self, user_id: int, cat_id: int, query_timestamp: int) -> float:
        """用户在候选文章类别的历史点击占比。"""
        hist = self.user_pos_click_hist.get(int(user_id)) if self.user_pos_click_hist else None
        if hist is None:
            return 0.0
        ts_pos, cat_pos = hist
        k = int(np.searchsorted(ts_pos, int(query_timestamp), side="left"))
        if k <= 0:
            return 0.0
        total = k
        cat_cnt = int(np.sum(cat_pos[:k] == int(cat_id)))
        return float(cat_cnt / total) if total > 0 else 0.0

    def region_ctr(self, region: Any, query_timestamp: int) -> float:
        """地区历史 CTR（mean(label)，仅使用 query_timestamp 之前的数据）。"""
        if region is None:
            return float(self.global_ctr)
        hist = self.region_hist_map.get(region) if self.region_hist_map else None
        if hist is None:
            return float(self.global_ctr)
        ts_arr, cumsum = hist
        k = int(np.searchsorted(ts_arr, int(query_timestamp), side="left"))
        if k <= 0:
            return float(self.global_ctr)
        pos = float(cumsum[k - 1])
        return float(pos / k)

    def article_ctr_and_clicks(self, article_id: int, query_timestamp: int) -> float:
        """文章历史 CTR 与历史总点击次数（仅使用 query_timestamp 之前的数据；总点击次数=sum(label==1)）。"""
        hist = self.article_hist_map.get(int(article_id)) if self.article_hist_map else None
        if hist is None:
            return float(self.global_ctr), 0
        ts_arr, cumsum = hist
        k = int(np.searchsorted(ts_arr, int(query_timestamp), side="left"))
        if k <= 0:
            return float(self.global_ctr), 0
        pos = float(cumsum[k - 1])
        ctr = float(pos / k)
        return ctr
