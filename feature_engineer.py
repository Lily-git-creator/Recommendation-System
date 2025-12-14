import pandas as pd
import numpy as np
import pickle
import os
import json
import hashlib
from typing import Dict, Optional, Any
import gc


class FeatureEngineer:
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
        # ---------- Embedding similarity ----------
        if emb_sim_path is not None:
            with open(emb_sim_path, "rb") as f:
                self.emb_sim_dict = pickle.load(f)
        else:
            self.emb_sim_dict = emb_sim_dict

        self.emb_recent_k = int(emb_recent_k)

        # ---------- Feature cache ----------
        self.feature_cache_enabled = bool(feature_cache_enabled)
        self.feature_cache_dir = feature_cache_dir or os.environ.get(
            "FEATURE_CACHE_DIR", "./.feature_cache"
        )
        try:
            os.makedirs(self.feature_cache_dir, exist_ok=True)
        except Exception:
            self.feature_cache_enabled = False

        # --- 0. 基础数据准备 ---
        # 静态文章信息 (永远不变，存字典查询快)
        print("Initializing Static Article Index...")
        self.article_static_map = (
            articles_info_df.set_index("article_id")[
                ["created_at_ts", "category_id", "words_count"]
            ]
            .to_dict(orient="index")
        )

        self.article_id_to_cat = (
            articles_info_df.set_index("article_id")["category_id"].to_dict()
        )

        # --- 1. 构建全局分布参考系 (用于实时 Rank) ---
        print("Building Distribution Reference for Real-time Ranking...")
        self._build_distribution_reference(click_log_df)

        wc = articles_info_df.get("words_count")
        if wc is not None:
            arr = articles_info_df["words_count"].dropna().values
            self.words_ref_values = np.sort(arr)
            self.words_ref_len = len(self.words_ref_values)
        else:
            self.words_ref_values = np.array([], dtype=np.float32)
            self.words_ref_len = 0

        # ---------- Context ----------
        self.context_cols = [
            "click_environment",
            "click_deviceGroup",
            "click_os",
            "click_country",
            "click_region",
            "click_referrer_type",
        ]
        self.user_top_context_map = {}
        self._build_user_top_context_map(click_log_df)

        click_log_df = self._merge_article_info(click_log_df, articles_info_df)
        # --- 1.6 用户/地区/文章统计特征参考（用于实时特征） ---
        self._build_user_category_stats(click_log_df)
        self._build_region_ctr_map(click_log_df)
        self._build_article_ctr_maps(click_log_df)

        # --- 2. 初始化用户/文章状态索引 ---
        print("Initializing User & Item State Index...")
        # 方案一：最新状态字典 (用于实时预测)
        self.user_latest_map = {} 
        self.article_pop_map = {}
        # 方案三：历史状态 Numpy 数组 (用于负采样回溯)
        self.user_hist_numpy = {}
        
        self._build_state_indices(click_log_df)
        print("Initialization Complete.")

    # =========================================================
    # 基础工具
    # =========================================================

    def _normalize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        if "click_article_id" in df.columns:
            df.rename(columns={"click_article_id": "article_id"}, inplace=True)
        if "timestamp" in df.columns and "click_timestamp" not in df.columns:
            df.rename(columns={"timestamp": "click_timestamp"}, inplace=True)
        return df
    
    def _emb_sim_lookup(self, a: int, b: int) -> float:
        """安全地查询两篇文章的 embedding 相似度（topK dict 不一定是对称的，所以双向试一次）。"""
        if self.emb_sim_dict is None:
            return 0.0
        d = self.emb_sim_dict.get(a)
        if d is not None and b in d:
            return float(d[b])
        d = self.emb_sim_dict.get(b)
        if d is not None and a in d:
            return float(d[a])
        return 0.0    

    # =========================================================
    # 缓存相关（✅ 已修正：都在类内）
    # =========================================================

    def _rt_feature_cache_key(self, df: pd.DataFrame, base_cols: list) -> str:
        use_df = df[base_cols].reset_index(drop=True)
        h = pd.util.hash_pandas_object(use_df, index=True).values
        sha = hashlib.sha1(h.tobytes())
        meta = {
            "cols": base_cols,
            "rows": len(use_df),
            "emb_recent_k": self.emb_recent_k,
            "class": self.__class__.__name__,
            "v": 1,
        }
        sha.update(json.dumps(meta, sort_keys=True).encode("utf-8"))
        return sha.hexdigest()

    def _rt_feature_cache_path(self, key: str) -> str:
        return os.path.join(self.feature_cache_dir, f"rt_features_{key}.pkl")

    def _load_rt_feature_cache(self, path: str):
        try:
            obj = pd.read_pickle(path)
            if isinstance(obj, dict) and "data" in obj:
                return obj["data"]
        except Exception:
            return None
        return None

    def _save_rt_feature_cache(self, path: str, df: pd.DataFrame):
        try:
            pd.to_pickle({"data": df}, path)
        except Exception:
            pass

    # =========================================================
    # 核心：实时特征计算（✅ 缩进 / 结构已修复）
    # =========================================================

    def compute_real_time_features(
        self, query_df: pd.DataFrame, force_recompute: bool = False
    ) -> pd.DataFrame:
        df = self._normalize_columns(query_df)

        if "click_timestamp" in df.columns:
            df = df.rename(columns={"click_timestamp": "timestamp"})

        required = {"user_id", "article_id", "timestamp"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"query_df missing columns: {missing}")

        label_col = "label" if "label" in df.columns else None
        ctx_cols = [c for c in self.context_cols if c in df.columns]

        base_cols = ["user_id", "article_id", "timestamp"]
        if ctx_cols:
            base_cols += ctx_cols
        if label_col:
            base_cols.append(label_col)

        iterator_df = df[base_cols]

        # ---------- Cache hit ----------
        if self.feature_cache_enabled and not force_recompute:
            key = self._rt_feature_cache_key(df, base_cols)
            path = self._rt_feature_cache_path(key)
            cached = self._load_rt_feature_cache(path)
            if cached is not None and len(cached) == len(iterator_df):
                print(f"【FeatureEngineer】命中缓存: {path}")
                return cached

        # ---------- Compute ----------
        chunk_size = 100000
        rows = []
        chunks = []

        for i, row in enumerate(iterator_df.itertuples(index=False, name=None)):
            uid, aid, ts = int(row[0]), int(row[1]), int(row[2])
            offset = 3

            row_ctx = {}
            for c in ctx_cols:
                row_ctx[c] = row[offset]
                offset += 1

            label_val = row[offset] if label_col else None

            feat = self.get_feature_single(uid, aid, ts)
            feat.update(self._resolve_context_features(uid, row_ctx, label_val))

            rows.append(feat)

            if len(rows) >= chunk_size:
                chunks.append(pd.DataFrame(rows))
                rows = []
                gc.collect()

        if rows:
            chunks.append(pd.DataFrame(rows))

        final_df = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()

        # ---------- Cache save ----------
        if self.feature_cache_enabled:
            key = self._rt_feature_cache_key(df, base_cols)
            path = self._rt_feature_cache_path(key)
            self._save_rt_feature_cache(path, final_df)
            print(f"【FeatureEngineer】已写入缓存: {path}")

        return final_df

    # =========================================================
    # 下面保留你原有的特征 / 状态逻辑（未改数学逻辑）
    # =========================================================

    def get_feature_single(self, user_id, article_id, query_timestamp):
        """
        【对外核心接口】获取单条样本特征
        """
        # --- 1. 获取文章静态特征 ---
        art_static = self.article_static_map.get(article_id)
        if art_static:
            created_at = art_static['created_at_ts']
            cat_id = art_static['category_id']
        else:
            created_at = 0
            cat_id = -1

        # --- 2. 获取用户/文章动态状态 ---
        u_state = None
        
        # 检查是否命中最新状态 (Hot Path - 方案一)
        # 逻辑：如果查询时间 >= 用户最后一次记录时间，说明是"未来"预测，直接用最新状态
        if user_id in self.user_latest_map:
            latest = self.user_latest_map[user_id]
            if query_timestamp >= latest['last_ts']:
                u_state = latest
        
        # 如果没命中 (Cold Path - 方案三 - 历史回溯)
        if u_state is None and user_id in self.user_hist_numpy:
            u_state = self._search_history_numpy(user_id, query_timestamp)
        
        # --- 3. 计算特征数值 ---
        
        # Defaults
        u_hist_count = 0
        u_last_cat = -1
        u_avg_gap = np.nan # 原始值
        
        if u_state:
            # 提取基础特征
            u_hist_count = u_state.get('hist_count', 0)
            u_last_cat = u_state.get('last_cat', -1)
            
            # 计算去极值平均 Gap
            g_cnt = u_state.get('gap_cnt', 0)
            if g_cnt >= 3:
                u_avg_gap = (u_state['gap_sum'] - u_state['gap_min'] - u_state['gap_max']) / (g_cnt - 2)

        # 文章侧统计特征：历史点击率、总点击次数（热度）
        article_hist_ctr = float(self.article_hist_ctr_map.get(article_id, np.nan)) if hasattr(self, 'article_hist_ctr_map') else np.nan
        article_total_clicks = int(self.article_total_clicks_map.get(article_id, 0)) if hasattr(self, 'article_total_clicks_map') else 0
        
        # --- 4. 计算 Rank 和 交叉特征 ---
        
        # Feature: user_seq_interval (Rank)
        user_seq_interval_rank = self._get_rank_fast(u_avg_gap, self.gap_ref_values, self.gap_ref_len)
        
        # Feature: article_words_count (Rank)
        # 文章字数越大，Rank 越高
        if art_static and ('words_count' in art_static):
            words_count = art_static.get('words_count', np.nan)
        else:
            words_count = np.nan
        article_words_count_rank = self._get_rank_fast(words_count, self.words_ref_values, self.words_ref_len)

        # Feature: character (Interaction)
        character = 1.0 - abs(user_seq_interval_rank - article_words_count_rank)
        
        # Feature: timeliness
        timeliness = query_timestamp - created_at
        
        # Feature: cat_match
        cat_match = 1 if (u_last_cat == cat_id) else 0

        # User Feature: 用户在传入文章类别的点击占比
        total_cnt = float(self.user_total_click_cnt.get(user_id, 0)) if hasattr(self, 'user_total_click_cnt') else 0.0
        cat_cnt = float(self.user_cat_click_cnt.get(user_id, {}).get(cat_id, 0)) if hasattr(self, 'user_cat_click_cnt') else 0.0
        user_click_cat_ratio = (cat_cnt / total_cnt) if total_cnt > 0 else 0.0

        # --- 5. Embedding 相似度交互特征 ---
        # 思路：候选文章与用户最近K篇已点击文章的相似度统计
        recent_articles = self._get_user_recent_articles(user_id, query_timestamp)
        if recent_articles.size > 0:
            last_article = int(recent_articles[-1])
            sim_last = self._get_emb_sim_score(article_id, last_article)
            sims = np.array([self._get_emb_sim_score(article_id, a) for a in recent_articles], dtype=np.float32)
            sim_max_k = float(sims.max()) if sims.size > 0 else 0.0
            sim_mean_k = float(sims.mean()) if sims.size > 0 else 0.0
        else:
            last_article = -1
            sim_last, sim_max_k, sim_mean_k = 0.0, 0.0, 0.0

        return {
            'user_id': user_id,
            'article_id': article_id,
            'click_timestamp': query_timestamp,
            # User Features
            'user_hist_click_count': u_hist_count,
            'user_seq_interval': user_seq_interval_rank, # Rank值
            'user_last_cat': u_last_cat,
            'user_click_cat_ratio': user_click_cat_ratio,  # 用户在候选文章类别的点击占比
            # Item Features
            'article_words_count_rank': article_words_count_rank, # Rank值
            'article_hist_ctr': article_hist_ctr,          # 文章历史点击率
            'article_total_clicks': article_total_clicks,    # 文章总点击次数（热度）
            # Context/Interaction Features
            'timeliness': timeliness,
            'cat_match': cat_match,
            'character': character,
            # Embedding Similarity Interaction Features
            'emb_sim_last': sim_last,
            'emb_sim_max_recentk': sim_max_k,
            'emb_sim_mean_recentk': sim_mean_k
        }


    def _resolve_context_features(
        self,
        user_id: int,
        row_ctx: Dict[str, Any],
        label: Optional[int],
    ) -> Dict[str, Any]:
        """
        根据 label 决定返回的上下文特征：
        - label == 1：正样本，直接返回 row_ctx
        - label == 0：负样本，优先使用该用户历史点击最多的上下文取值；缺失则回退到 row_ctx
        - 其他/缺失：直接返回 row_ctx
        """
        if row_ctx is None:
            row_ctx = {}

        # 统一 label 为 int（或 None）
        try:
            lab = None if label is None else int(label)
        except Exception:
            lab = None

        if lab == 1:
            return row_ctx

        if lab == 0:
            user_top = self.user_top_context_map.get(int(user_id), {})
            resolved = {}
            for c in getattr(self, "context_cols", []):
                if c in user_top:
                    resolved[c] = user_top[c]
                else:
                    resolved[c] = row_ctx.get(c, None)
            return resolved

        return row_ctx

    # ---- 以下方法保持最小实现（不影响缓存修复） ----
    def _build_distribution_reference(self, df):
        """
        离线计算全量数据的分布，生成“尺子”，用于在线将数值转化为 Rank (PCT)
        """
        # A. 用户间隔分布 (User Gap Distribution)
        df = self._normalize_columns(df)
        df_sorted = df.sort_values(['user_id', 'click_timestamp'])
        # 计算 Gap (分钟)
        df_sorted['gap'] = df_sorted.groupby('user_id')['click_timestamp'].diff() / (1000 * 60.0)
        
        # 聚合统计
        valid_gaps = df_sorted[df_sorted['gap'].notna() & (df_sorted['gap'] >= 0)]
        stats = valid_gaps.groupby('user_id')['gap'].agg(['sum', 'min', 'max', 'count'])
        
        # 去极值平均公式
        mask = stats['count'] >= 3
        raw_intervals = (stats.loc[mask, 'sum'] - stats.loc[mask, 'min'] - stats.loc[mask, 'max']) / (stats.loc[mask, 'count'] - 2)
        
        # 保存排序后的数组 (Reference Array)
        self.gap_ref_values = np.sort(raw_intervals.values)
        self.gap_ref_len = len(self.gap_ref_values)

        # B. 文章热度分布 (Article Popularity Distribution)
        pop_counts = df.groupby('article_id').size()
        self.pop_ref_values = np.sort(pop_counts.values)
        self.pop_ref_len = len(self.pop_ref_values)

    def _build_user_top_context_map(self, df: pd.DataFrame) -> None:
        """
        为每个用户统计其历史点击中出现次数最多的上下文取值（用于负样本构造）。
        需要 df 中包含 user_id 以及 context_cols 中的列；若缺失则跳过该列。
        结果结构：self.user_top_context_map[user_id][col] = top_value
        """
        self.user_top_context_map = {}
        if df is None or df.empty:
            return

        # 仅处理存在的列
        exist_cols = [c for c in getattr(self, "context_cols", []) if c in df.columns]
        if not exist_cols:
            return

        # 逐列统计每个 user 的 top1（出现次数最多）取值
        for col in exist_cols:
            # groupby 计数： (user_id, value) -> cnt
            g = (
                df.groupby(["user_id", col], dropna=False)
                .size()
                .reset_index(name="cnt")
            )
            if g.empty:
                continue

            # 每个 user 取 cnt 最大的那一行
            idxmax = g.groupby("user_id")["cnt"].idxmax()
            top = g.loc[idxmax, ["user_id", col]]

            # 写回 map
            for uid, val in top.itertuples(index=False, name=None):
                if uid not in self.user_top_context_map:
                    self.user_top_context_map[uid] = {}
                self.user_top_context_map[uid][col] = val

    def _merge_article_info(self, click_log_df: pd.DataFrame, articles_info_df: pd.DataFrame) -> pd.DataFrame:
        """
        将 articles_info_df 中的 article 静态信息合并到 click_log_df 中（至少包含 category_id）。
        兼容 click_log_df 使用 click_article_id 或 article_id 的情况。
        """
        df = self._normalize_columns(click_log_df)
        cols = ["article_id", "category_id", "created_at_ts", "words_count"]

        df = df.merge(
            articles_info_df[cols],
            on='article_id',
            how='left'
        )
        return df
    

    def _build_user_category_stats(self, df: pd.DataFrame) -> None:
        """
        构建用户在各类别上的点击次数与总点击次数，用于计算：
        - 用户在传入文章类别的点击占比 = user_cat_click_cnt / user_total_click_cnt
        """
        self.user_total_click_cnt = {}
        self.user_cat_click_cnt = {}

        if df is None or df.empty:
            return
        if 'user_id' not in df.columns or 'category_id' not in df.columns:
            return

        # 总点击次数
        total = df.groupby('user_id').size()
        self.user_total_click_cnt = total.to_dict()

        # 分类别点击次数
        g = df.groupby(['user_id', 'category_id']).size().reset_index(name='cnt')
        for uid, cat, cnt in g.itertuples(index=False, name=None):
            self.user_cat_click_cnt.setdefault(int(uid), {})[int(cat)] = int(cnt)
   
    def _build_region_ctr_map(self, df: pd.DataFrame) -> None:
        """
        构建地区平均点击率（CTR）：
        - 若 df 存在 label：CTR = mean(label)
        - 否则：无法计算 CTR，返回 NaN
        """
        self.region_ctr_map = {}
        self.global_ctr = np.nan

        if df is None or df.empty:
            return
        if 'click_region' not in df.columns or 'label' not in df.columns:
            return

        # 全局 CTR
        try:
            self.global_ctr = float(df['label'].mean())
        except Exception:
            self.global_ctr = np.nan

        # 地区 CTR
        region_ctr = df.groupby('click_region')['label'].mean()
        self.region_ctr_map = region_ctr.to_dict()

    def _build_article_ctr_maps(self, df: pd.DataFrame) -> None:
        """
        构建文章侧统计：
        - 历史点击率 article_hist_ctr
        - 文章总点击次数 article_total_clicks（label==1 的次数；若无 label 则用总次数近似）
        """
        self.article_hist_ctr_map = {}
        self.article_total_clicks_map = {}

        if df is None or df.empty:
            return

        # 兼容文章列
        art_col = 'click_article_id' if 'click_article_id' in df.columns else ('article_id' if 'article_id' in df.columns else None)
        if art_col is None:
            return

        if 'label' in df.columns:
            grp = df.groupby(art_col)['label']
            total = grp.size()
            clicks = grp.sum()  # label=1 计为点击/正样本
            ctr = (clicks / total).replace([np.inf, -np.inf], np.nan)
            self.article_hist_ctr_map = ctr.to_dict()
            self.article_total_clicks_map = clicks.astype(int).to_dict()
        else:
            total = df.groupby(art_col).size()
            self.article_hist_ctr_map = {k: 1.0 for k in total.index}
            self.article_total_clicks_map = total.astype(int).to_dict()

    def _build_state_indices(self, df):
        """
        构建状态索引：
        1. 模拟重放历史数据，计算每一步的状态。
        2. 将最后的状态存入 user_latest_map (方案一)。
        3. 将历史每一步的状态存入 user_hist_numpy (方案三)。
        """
        df = self._normalize_columns(df)
        # 预先计算好所有需要的中间变量
        df = df.sort_values('click_timestamp')
        
        # 为了构建 Numpy 历史索引，我们需要逐行(或分组)计算历史状态
        # 这是一个耗时操作，但在 Init 阶段做一次即可
        
        # 初始化文章热度
        # 注意：这里我们存的是截止到目前的最终热度，用于方案一
        self.article_pop_map = df.groupby('article_id').size().to_dict()
        
        # 按用户分组处理
        for uid, group in df.groupby('user_id'):
            # 提取时间戳
            ts_arr = group['click_timestamp'].values.astype(np.int64)
            art_arr = group['article_id'].values.astype(np.int64)
            cats_arr = group['category_id'].values.astype(np.int32) # 假设 merged 了 category
            if 'category_id' in group.columns:
                cats_arr = group['category_id'].values.astype(np.int32)
            else:
                cats_arr = np.array([self.article_id_to_cat.get(aid, -1) for aid in group['article_id']], dtype=np.int32)

            # 计算 Gap 流
            # 转换成 float 分钟
            gaps = np.diff(ts_arr, prepend=ts_arr[0]) / (1000 * 60.0)
            gaps[0] = 0 # 第一条 gap 为 0
            
            # --- 向量化计算累计状态 (用于方案三 Numpy 存储) ---
            # 我们需要存储每一步发生时的: count, avg_interval_val
            n = len(group)
            
            # 1. Count (发生前是 0..n-1，发生后是 1..n)
            # 我们存发生后的状态
            hist_cnts = np.arange(1, n + 1, dtype=np.int32)
            

            # 手动计算一遍精确的 stats 用于初始化 latest_map
            valid_g_arr = gaps[1:] # 排除第一个 0
            if len(valid_g_arr) > 0:
                g_sum = np.sum(valid_g_arr)
                g_min = np.min(valid_g_arr)
                g_max = np.max(valid_g_arr)
                g_cnt = len(valid_g_arr)
            else:
                g_sum, g_min, g_max, g_cnt = 0.0, 999999.0, -1.0, 0
            
            self.user_latest_map[uid] = {
                'last_ts': ts_arr[-1],
                'last_cat': cats_arr[-1],
                'last_article': int(art_arr[-1]),
                'hist_count': n,
                'gap_sum': g_sum,
                'gap_min': g_min,
                'gap_max': g_max,
                'gap_cnt': g_cnt
            }
            
            # --- 构建方案三 (Numpy) 的历史快照 ---
            # 为了节省内存，我们不存 sum/min/max 数组，只存计算好的 avg_interval 值
            # 重新计算每一步的 avg (这里简化处理，仅存必要的 snapshot)
            # 在实际工程中，为了省内存，通常方案三只存基础指标，复杂指标用最新值近似或仅在最近N条回溯
            
            # 这里我们存储：时间戳，点击次数，类别，以及一个预计算好的 avg_gap
            # 仅作演示，不做完整向量化 gap 计算
            n = len(ts_arr)

            # 1) cnt：0..n-1
            gap_cnt_arr = np.arange(n, dtype=np.int32)  # 第0条没有gap

            # 2) sum：前缀和（因为 gaps[0]=0，所以天然就是“有效gap”的sum）
            gap_sum_arr = np.cumsum(gaps).astype(np.float32)

            # 3) min/max：对有效gap做 prefix min/max
            INF = np.float32(1e9)
            valid = gaps.astype(np.float32).copy()
            valid[0] = INF  # 让第0条不参与 min

            gap_min_arr = np.minimum.accumulate(valid)
            gap_min_arr[0] = INF  # idx=0时没意义

            valid2 = gaps.astype(np.float32).copy()
            valid2[0] = -INF

            gap_max_arr = np.maximum.accumulate(valid2)
            gap_max_arr[0] = -INF  # idx=0时没意义

            # 你原来已有的 hist_cnts/cats_arr/art_arr/ts_arr 继续保留
            self.user_hist_numpy[uid] = (
                ts_arr,
                hist_cnts,     # 已有：1..n
                cats_arr,
                art_arr,
                gap_sum_arr,
                gap_min_arr,
                gap_max_arr,
                gap_cnt_arr
            )

    def _get_rank_fast(self, value, ref_sorted_arr, ref_len):
        """
        在线 Rank 核心算法：二分查找
        """
        if ref_len == 0 or np.isnan(value): return 0.5
        idx = np.searchsorted(ref_sorted_arr, value, side='right')
        return idx / ref_len

    def _get_emb_sim_score(self, a: int, b: int) -> float:
        """从 TopK 相似度字典中查两篇文章的相似度（双向兜底）。"""
        if self.emb_sim_dict is None:
            return 0.0
        d = self.emb_sim_dict.get(int(a))
        if d is not None:
            s = d.get(int(b))
            if s is not None:
                return float(s)
        d2 = self.emb_sim_dict.get(int(b))
        if d2 is not None:
            s = d2.get(int(a))
            if s is not None:
                return float(s)
        return 0.0

    def _get_user_recent_articles(self, user_id: int, query_timestamp: int) -> np.ndarray:

        """取用户在 query_timestamp 之前(含)最近 K 篇点击文章的 article_id 数组。"""
        if user_id not in self.user_hist_numpy:
            return np.array([], dtype=np.int64)
        ts_arr = self.user_hist_numpy[user_id][0]
        art_arr = self.user_hist_numpy[user_id][3]
        idx = np.searchsorted(ts_arr, query_timestamp, side='right') - 1
        if idx < 0:
            return np.array([], dtype=np.int64)
        k = self.emb_recent_k
        start = max(0, idx - k + 1)
        return art_arr[start:idx + 1]
    

    def _search_history_numpy(self, user_id, timestamp):
        ts_arr, cnt_arr, cat_arr, art_arr, gap_sum_arr, gap_min_arr, gap_max_arr, gap_cnt_arr = self.user_hist_numpy[user_id]

        idx = np.searchsorted(ts_arr, timestamp, side='left') - 1
        if idx < 0:
            return None

        return {
            'hist_count': int(cnt_arr[idx]),
            'last_cat': int(cat_arr[idx]),
            'last_article': int(art_arr[idx]),
            'hist_idx': int(idx),

            'gap_cnt': int(gap_cnt_arr[idx]),
            'gap_sum': float(gap_sum_arr[idx]),
            'gap_min': float(gap_min_arr[idx]) if gap_cnt_arr[idx] > 0 else 0.0,
            'gap_max': float(gap_max_arr[idx]) if gap_cnt_arr[idx] > 0 else 0.0,
        }


    def update_interaction(self, user_id, article_id, timestamp):
        """
        【流式更新】：模型训练完一条数据后，更新状态
        """
        # 1. 更新文章热度 (Dict)
        self.article_pop_map[article_id] = self.article_pop_map.get(article_id, 0) + 1
        
        # 2. 获取文章静态 Category
        art_info = self.article_static_map.get(article_id, {})
        cat_id = art_info.get('category_id', -1)
        
        # 3. 更新用户状态 (Dict)
        if user_id not in self.user_latest_map:
            # 新用户初始化
            self.user_latest_map[user_id] = {
                'last_ts': timestamp,
                'last_cat': cat_id,
                'last_article': article_id,
                'hist_count': 1,
                'gap_sum': 0.0, 'gap_min': 99999.0, 'gap_max': -1.0, 'gap_cnt': 0
            }
        else:
            state = self.user_latest_map[user_id]
            last_ts = state['last_ts']
            
            # 计算 Gap
            gap = (timestamp - last_ts) / (1000 * 60.0)
            if gap < 0: gap = 0
            
            # 更新基础状态
            state['last_ts'] = timestamp
            state['last_cat'] = cat_id
            state['last_article'] = article_id
            state['hist_count'] += 1
            
            # 更新流式 Gap 统计 (Sum, Min, Max)
            state['gap_cnt'] += 1
            state['gap_sum'] += gap
            if gap < state['gap_min']: state['gap_min'] = gap
            if gap > state['gap_max']: state['gap_max'] = gap
            
        # 注意：Numpy 的历史记录通常由定时的批处理作业（Batch Job）追加，
        # 实时流中频繁 append numpy 性能太差，这里省略 Numpy 的实时 update。