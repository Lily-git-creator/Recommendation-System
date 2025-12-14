import pandas as pd
import numpy as np
import lightgbm as lgb
import xgboost as xgb
import catboost as cb
import gc
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple

class ModelTrainer(ABC):
    """
    Ranking 模型训练基类
    """
    def __init__(self, feature_engineer, params: Dict = None, categorical_features: List[str] = None):
        self.fe = feature_engineer
        self.params = params
        self.categorical_features = categorical_features if categorical_features else []
        self.model = None
        self.feature_cols: List[str] = []
        
        # 定义关键列名，便于统一修改
        self.col_user = 'user_id'
        self.col_item = 'article_id'
        self.col_time = 'click_timestamp'
        self.col_label = 'label'

    def _seek_features(self, df: pd.DataFrame, is_train: bool = True) -> pd.DataFrame:
        """调用 FeatureEngineer 计算特征"""
        if self.fe:
            return self.fe.compute_real_time_features(df, is_train)
        return df

    def _prepare_data(self, df: pd.DataFrame, is_train: bool = True) -> pd.DataFrame:
        """
        通用数据准备：特征计算 -> 排除非特征列 -> 排序
        Ranking 任务必须按照 user_id (query) 排序
        """
        # 1. 计算特征
        df = self._seek_features(df, is_train)
        
        # 2. 确定特征列 (仅在训练集确定一次)
        if is_train:
            exclude_cols = [self.col_user, self.col_item, self.col_time, self.col_label]
            self.feature_cols = [c for c in df.columns if c not in exclude_cols]
            print(f"【Trainer】特征数量: {len(self.feature_cols)}")
        
        # 3. 排序 (Ranking 模型训练和评估的必要步骤)
        # 使用 mergesort 保持稳定性
        df = df.sort_values(by=[self.col_user, self.col_time], kind='mergesort')
        return df

    def _detect_feature_cols(self, df: pd.DataFrame):
        """辅助函数：推断特征列"""
        exclude_cols = [self.col_user, self.col_item, self.col_time, self.col_label]
        # 过滤掉不在 exclude 列表中的列作为特征
        self.feature_cols = [c for c in df.columns if c not in exclude_cols]

    def _get_group_info(self, df: pd.DataFrame) -> np.ndarray:
        """获取每个 Query (User) 下的样本数量，用于 LGBM 和 XGB"""
        return df.groupby(self.col_user, sort=False).size().values

    @abstractmethod
    def _train_impl(self, train_df: pd.DataFrame, val_df: pd.DataFrame):
        """子类需实现具体的训练逻辑"""
        pass

    @abstractmethod
    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """子类需实现具体的预测逻辑，返回分数数组"""
        pass

    def train(self, train_df: pd.DataFrame, val_df: pd.DataFrame, is_prepared: bool = False):
        """模板方法：对外统一的训练接口"""
        if is_prepared:
            train_df1 = train_df.copy()
            val_df1 = val_df.copy()
        else:
            print(f">> [Trainer] 开始数据准备...")
            train_df1 = self._prepare_data(train_df, is_train=True)
            val_df1 = self._prepare_data(val_df, is_train=False)
            
        if not self.feature_cols:
            self._detect_feature_cols(train_df1)
            
        print(f"【Trainer】开始调用底层模型训练...")
        self.model = self._train_impl(train_df1, val_df1)
        return self.model

    def evaluate(self, df: pd.DataFrame, top_k: int = 5, is_prepared: bool = False):
        """统一的评估逻辑 (MRR@K)"""
        print(f"【Trainer】正在计算 MRR@{top_k}...")
        
        if is_prepared:
            df_eval = df.copy()
        else: 
            df_eval = self._prepare_data(df.copy(), is_train=False)
        # 2. 预测分数 (调用子类实现的 predict)
        preds = self.predict(df_eval)
        df_eval['pred_score'] = preds
        
        # 3. 排序：用户ID -> 预测分降序
        df_eval = df_eval.sort_values(by=[self.col_user, 'pred_score'], ascending=[True, False])
        
        # 4. 取 Top K
        df_topk = df_eval.groupby(self.col_user).head(top_k).copy()
        
        # 5. 计算 Rank (1-based)
        df_topk['rank'] = df_topk.groupby(self.col_user).cumcount() + 1
        
        # 6. 计算 MRR
        # 筛选出命中的行 (label=1)
        hits = df_topk[df_topk[self.col_label] == 1].copy()
        hits['reciprocal_rank'] = 1 / hits['rank']
        
        # 注意：分母是“总用户数”，不是“命中的用户数”
        total_users = df_eval[self.col_user].nunique()
        mrr_score = hits['reciprocal_rank'].sum() / total_users
        
        print(f"========================================")
        print(f"MRR@{top_k} Score: {mrr_score:.5f}")
        print(f"========================================")
        return mrr_score