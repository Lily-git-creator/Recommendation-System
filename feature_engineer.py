# feature_engineer/core.py
from __future__ import annotations

import gc
import os
import pickle
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from cache import RTFeatureCache
from context import ContextResolver
from distribution import DistributionReference
from emb_sim import EmbeddingSimilarity
from state_index import StateIndex
from time_aware import TimeAwareStats
from utils import normalize_columns

CACHE_FILENAME = "train_features.pkl"


class FeatureEngineer:
    """
    - 负责：初始化各组件、构建索引、对外提供 compute_real_time_features / get_feature_single
    - 特征字段名与旧实现保持一致
    """

    def __init__(
        self,
        click_log_df: pd.DataFrame,
        articles_info_df: pd.DataFrame,
        emb_sim_dict: Optional[Dict[int, Dict[int, float]]] = None,
        emb_sim_path: Optional[str] = None,
        emb_recent_k: int = 5,
        feature_cache_dir: Optional[str] = None,
        feature_cache_enabled: bool = True,
    ):
        self.emb_recent_k = int(emb_recent_k)

        # ---------- Embedding similarity ----------
        if emb_sim_path is not None:
            with open(emb_sim_path, "rb") as f:
                loaded = pickle.load(f)
            self.emb = EmbeddingSimilarity(loaded)
        else:
            self.emb = EmbeddingSimilarity(emb_sim_dict)

        # ---------- Cache ----------
        cache_dir = feature_cache_dir or os.environ.get("FEATURE_CACHE_DIR", "./.feature_cache")
        self.feature_cache_enabled = bool(feature_cache_enabled)
        self.cache = RTFeatureCache(cache_dir, enabled=self.feature_cache_enabled)

        # ---------- Article static map ----------

        self.article_static_map: Dict[int, Dict[str, Any]] = (
            articles_info_df.set_index("article_id")[["created_at_ts", "category_id", "words_count"]]
            .to_dict(orient="index")
        )

        # ---------- Merge article info into click log ----------
        click_log_df = self._merge_article_info(click_log_df, articles_info_df)

        # ---------- Context ----------
        self.context_cols = [
            "click_environment",
            "click_deviceGroup",
            "click_os",
            "click_country",
            "click_region",
            "click_referrer_type",
            "category_id",
        ]
        self.context = ContextResolver(self.context_cols)

        # ---------- Distribution references ----------
        self.distribution = DistributionReference()

        # ---------- Time-aware stats ----------
        self.time_status = TimeAwareStats()

        # ---------- State indices ----------
        self.state = StateIndex(emb_recent_k=self.emb_recent_k)

        # ========== Build all indices ==========
        print("生成用户上下文偏好字典...")
        self.context.build_user_top_context_map(click_log_df)

        print("构建时间感知统计索引...")
        self.time_status.build(click_log_df)

        print("构建分布参考尺子（gap/words rank）...")
        self.distribution.build_gap_reference(click_log_df)
        self.distribution.build_words_reference(articles_info_df)

        print("初始化用户状态索引...")
        self.state.build(click_log_df, self.article_static_map)
        print("初始化完成！")

        print("构建文章侧统计特征...")
        self._build_article_ctr_maps(click_log_df)

    # ------------------------ helpers ------------------------

    def _merge_article_info(self, click_log_df: pd.DataFrame, articles_info_df: pd.DataFrame) -> pd.DataFrame:
        """
        将 articles_info_df 中的 article 静态信息合并到 click_log_df 中（至少包含 category_id）。
        兼容 click_log_df 使用 click_article_id 或 article_id 的情况。
        """
        df = normalize_columns(click_log_df)
        cols = ["article_id", "category_id", "created_at_ts", "words_count"]
        cols = [c for c in cols if c in articles_info_df.columns]
        return df.merge(articles_info_df[cols], on="article_id", how="left")

    def _build_article_ctr_maps(self, df: pd.DataFrame) -> None:
        """
        构建文章侧统计：
        - 历史点击率 article_hist_ctr
        - 文章总点击次数 article_total_clicks（label==1 的次数；若无 label 则用总次数近似）
        """
        self.article_hist_ctr_map: Dict[int, float] = {}

        if df is None or df.empty:
            return

        # 兼容文章列
        art_col = "article_id" if "article_id" in df.columns else None
        if art_col is None:
            return

        if "label" in df.columns:
            group = df.groupby(art_col)["label"]
            total = group.size()
            clicks = group.sum()  # label=1 计为点击/正样本
            ctr = (clicks / total).replace([np.inf, -np.inf], np.nan)
            self.article_hist_ctr_map = ctr.to_dict()
        else:
            total = df.groupby(art_col).size()
            self.article_hist_ctr_map = {int(k): 1.0 for k in total.index}

    # ------------------------ public APIs ------------------------

    def compute_real_time_features(self, query_df: pd.DataFrame, is_train: bool = True, force_recompute: bool = False) -> pd.DataFrame:
        """
        输入 query_df，至少含 user_id/article_id/timestamp 或 click_timestamp，输出按行生成的特征 DataFrame
        """
        df = normalize_columns(query_df)

        # 兼容 query_df 用 click_timestamp
        if "click_timestamp" in df.columns and "timestamp" not in df.columns:
            df = df.rename(columns={"click_timestamp": "timestamp"})

        required = {"user_id", "article_id", "timestamp"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"query_df missing columns: {missing}")

        label_col = "label" if "label" in df.columns else None
        ctx_cols = [c for c in self.context_cols if c in df.columns]

        # cache key 只依赖最小必要列
        base_cols = ["user_id", "article_id", "timestamp"]
        if label_col:
            base_cols.append(label_col)
        base_cols += ctx_cols
        base_cols = list(dict.fromkeys(base_cols))  # 保序去重

        iterator_df = df[base_cols]

        # ---------- Cache hit ----------
        if self.feature_cache_enabled and not force_recompute:
            if (
                self.feature_cache_enabled
                and not force_recompute
            ):
                cached = self.cache.load(CACHE_FILENAME)
                if cached is not None and len(cached) == len(df):
                    return cached
                if cached is not None and len(cached) == len(iterator_df):
                    print(f"【FeatureEngineer】命中缓存: {CACHE_FILENAME}")
                    return cached

        # ---------- Compute ----------
        chunk_size = 100000
        rows = []
        chunks = []

        for _, row in iterator_df.iterrows():
            uid = int(row["user_id"])
            aid = int(row["article_id"])
            ts = int(row["timestamp"])
            label_val = int(row[label_col]) if label_col else None

            feat = self.get_feature_single(uid, aid, ts)

            # context
            row_ctx = {c: row.get(c, None) for c in ctx_cols}
            feat.update(self.context.resolve(uid, row_ctx, label_val, is_train))

            rows.append(feat)
            if len(rows) >= chunk_size:
                chunk_rows = pd.DataFrame(rows)

                for col in chunk_rows.columns:
                    if chunk_rows[col].dtype == 'float64':
                        chunk_rows[col] = chunk_rows[col].astype('float32')
                chunks.append(chunk_rows)
                rows = []
                gc.collect()

        if rows:
            chunks.append(pd.DataFrame(rows))

        final_df = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()

        # ---------- Cache save ----------
        if self.feature_cache_enabled:
            if (
                self.feature_cache_enabled
            ):
                self.cache.save(CACHE_FILENAME, final_df)
            print(f"【FeatureEngineer】已写入缓存: {CACHE_FILENAME}")

        return final_df

    def get_feature_single(self, user_id: int, article_id: int, query_timestamp: int) -> Dict[str, Any]:
        """
        获取单条样本特征
        """
        user_id = int(user_id)
        article_id = int(article_id)
        query_timestamp = int(query_timestamp)

        # --- 1. 获取文章静态特征 ---
        art_static = self.article_static_map.get(article_id)
        if art_static:
            created_at = int(art_static.get("created_at_ts", 0) or 0)
            cat_id = int(art_static.get("category_id", -1) or -1)
            words_count = art_static.get("words_count", np.nan)
        else:
            created_at = 0
            cat_id = -1
            words_count = np.nan

        # --- 2. 获取用户/文章动态状态 ---
        u_state = self.state.lookup_user_state(user_id, query_timestamp)

        if u_state is None:
            u_hist_count = 0
            u_last_cat = -1
            u_avg_gap = np.nan
        else:
            u_hist_count = int(u_state.get("hist_count", 0))
            u_last_cat = int(u_state.get("last_cat", -1))

            # 去极值平均 gap（分钟）
            u_avg_gap = np.nan
            g_cnt = int(u_state.get("gap_cnt", 0))
            if g_cnt >= 3:
                try:
                    u_avg_gap = (float(u_state["gap_sum"]) - float(u_state["gap_min"]) - float(u_state["gap_max"])) / (g_cnt - 2)
                except Exception:
                    u_avg_gap = np.nan

        # Rank 和交叉特征 
        user_seq_interval_rank = self.distribution.rank(u_avg_gap, self.distribution.gap_ref_values, self.distribution.gap_ref_len)
        article_words_count_rank = self.distribution.rank(words_count, self.distribution.words_ref_values, self.distribution.words_ref_len)

        character = 1.0 - abs(user_seq_interval_rank - article_words_count_rank)
        timeliness = query_timestamp - created_at
        cat_match = 1 if (u_last_cat == cat_id) else 0

        # 用户在候选文章类别的点击占比
        user_click_cat_ratio = self.time_status.user_click_cat_ratio(user_id, cat_id, query_timestamp)
        article_hist_ctr = self.time_status.article_ctr_and_clicks(article_id, query_timestamp)
        region_avg_ctr = self.time_status.region_ctr(art_static.get("click_region") if art_static else None, query_timestamp)

        # --- 4. Embedding Similarity Interaction Features ---
        # 最近 K 篇
        recent_articles = self.state.get_recent_articles(user_id, query_timestamp)
        if recent_articles.size > 0:
            last_article = int(recent_articles[-1])
            sim_last = self.emb.score(article_id, last_article)
            sims = np.array([self.emb.score(article_id, int(a)) for a in recent_articles], dtype=np.float32)
            sim_max_k = float(sims.max()) if sims.size > 0 else 0.0
            sim_mean_k = float(sims.mean()) if sims.size > 0 else 0.0
        else:
            sim_last, sim_max_k, sim_mean_k = 0.0, 0.0, 0.0

        return {
            "user_id": user_id,
            "article_id": article_id,
            "click_timestamp": query_timestamp,
            # User Features
            "user_hist_click_count": u_hist_count,
            "user_seq_interval": user_seq_interval_rank,  # Rank
            "user_last_cat": u_last_cat,
            "user_click_cat_ratio": user_click_cat_ratio,
            # Item Features
            "article_words_count_rank": article_words_count_rank,  # Rank
            "article_hist_ctr": article_hist_ctr,
            "region_avg_ctr": region_avg_ctr,
            # Context/Interaction Features
            "timeliness": timeliness,
            "cat_match": cat_match,
            "character": character,
            # Embedding Similarity Interaction Features
            "emb_sim_last": sim_last,
            "emb_sim_max_recentk": sim_max_k,
            "emb_sim_mean_recentk": sim_mean_k,
        }
