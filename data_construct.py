# data_construct.py
import pandas as pd
import numpy as np
import random
from tqdm import tqdm
import gc

class DataConstructor:
    def __init__(self, trn_path, tst_path, articles_path, click_log_df=None):
        self.trn_path = trn_path
        self.tst_path = tst_path
        self.articles_path = articles_path
        self.click_log_df = click_log_df
        self.all_article_ids = set()
        self._load_articles()
        
    def _load_articles(self):
        """仅加载文章ID，保证负采样池完整"""
        print(f"【Data】读取文章列表: {self.articles_path}")
        articles_info = pd.read_csv(self.articles_path)
        self.all_article_ids = set(articles_info['article_id'].values)

    def load_click_data(self):
        """
        公开方法：加载并处理点击日志
        用户实例化类后，显式调用此方法获取日志，然后进行切分
        """
        if self.click_log_df is not None:
            print("【Data】使用预加载数据...")
            click_log = self.click_log_df.copy()
            if 'timestamp' not in click_log.columns:
                click_log['timestamp'] = click_log['click_timestamp']
        else:
            print("【Data】读取原始数据...")
            trn_df = pd.read_csv(self.trn_path)
            tst_df = pd.read_csv(self.tst_path)
            click_log = pd.concat([trn_df, tst_df], axis=0)
            click_log['timestamp'] = click_log['click_timestamp']
        
        click_log = click_log.sort_values('timestamp').reset_index(drop=True)
        return click_log
    
    def _get_train_user_stats(self, train_log):
        """
        计算训练集中用户的统计信息：
        1. 平均点击间隔 (avg_interval)
        2. 最后一次点击时间 (last_ts)
        """
        print("【Data】统计用户历史行为特征 (Interval & Last Time)...")
        train_log = train_log.sort_values(['user_id', 'click_timestamp'])
        
        # 1. 计算最后一次点击时间
        user_last_ts = train_log.groupby('user_id')['click_timestamp'].last().to_dict()
        
        # 2. 计算平均点击间隔
        def calc_mean_diff(x):
            if len(x) < 2:
                return 0.0
            return x.diff().mean()

        user_avg_interval = train_log.groupby('user_id')['click_timestamp'].apply(calc_mean_diff).to_dict()
        
        return user_last_ts, user_avg_interval

    def build_validation_set(self, valid_log, recall_results, user_last_ts, user_avg_interval=None):
        print("【Data】构建验证集...")
        val_data = []
        ground_truth = valid_log.groupby('user_id')['click_article_id'].apply(set).to_dict()
        
        real_time_map = valid_log.set_index(['user_id', 'click_article_id'])['click_timestamp'].to_dict()
        
        non_zero_intervals = [v for v in user_avg_interval.values() if v != 0]
        global_val_interval = np.mean(non_zero_intervals) if non_zero_intervals else 0
        
        # 只处理在 valid_log 中出现的用户
        users_to_process = list(ground_truth.keys())
        
        for user_id in tqdm(users_to_process, desc="Val Users"):
            true_clicks = ground_truth[user_id]
            candidates = recall_results.get(user_id, [])
            
            if user_id in user_last_ts:
                last_time = user_last_ts[user_id]
                interval = user_avg_interval.get(user_id, 0)
                if interval == 0:
                    interval = global_val_interval
                pred_time_for_neg = last_time + interval
            else:
                pred_time_for_neg = valid_log[valid_log['user_id'] == user_id]['click_timestamp'].min()
            
            for item_id in candidates:
                if item_id in true_clicks:
                    label = 1
                    click_timestamp = real_time_map.get((user_id, item_id), pred_time_for_neg)
                else:
                    label = 0
                    click_timestamp = pred_time_for_neg
                    
                val_data.append([user_id, item_id, label, click_timestamp])
                
        df_val = pd.DataFrame(val_data, columns=['user_id', 'article_id', 'label', 'click_timestamp'])
        return df_val

    def build_mixed_train_set(self, train_log, recall_results, user_avg_interval, hard_neg_num=5, easy_neg_num=3):
        print(f"【Data】构建训练集 (1正 {hard_neg_num}困难 {easy_neg_num}简单)...")
        train_data = []
        all_articles_list = list(self.all_article_ids)
        grouped = train_log.groupby('user_id')
        non_zero_intervals = [v for v in user_avg_interval.values() if v != 0]
        global_val_interval = np.mean(non_zero_intervals) if non_zero_intervals else 0
        
        for user_id, hist in tqdm(grouped, desc="Train Users"):
            pos_list = set(hist['click_article_id'].values)
            recall_items = recall_results.get(user_id, [])
            
            # 困难负样本：在召回列表中，但用户没点
            hard_candidates = [x for x in recall_items if x not in pos_list]
            
            avg_gap = user_avg_interval.get(user_id, global_val_interval)
            
            last_click_ts = None
            
            for _, row in hist.iterrows():
                pos_item = row['click_article_id']
                current_ts = row['click_timestamp']
                
                # 正样本
                train_data.append([user_id, pos_item, 1, current_ts])
                
                # 召回失败的作为困难负样本
                if len(hard_candidates) > 0:
                    current_hard_num = min(len(hard_candidates), hard_neg_num)
                    chosen_hard = random.sample(hard_candidates, current_hard_num)
                    
                    if last_click_ts is not None:
                        hard_ts = last_click_ts + avg_gap
                    else:
                        hard_ts = current_ts
                    
                    for item in chosen_hard:
                        train_data.append([user_id, item, 0, hard_ts])

                # 随机采样的作为简单负样本
                for _ in range(easy_neg_num):
                    rand_item = random.choice(all_articles_list)
                    while rand_item in pos_list:
                        rand_item = random.choice(all_articles_list)
                    train_data.append([user_id, rand_item, 0, current_ts])
                    
                last_click_ts = current_ts
        
        df_train = pd.DataFrame(train_data, columns=['user_id', 'article_id', 'label', 'click_timestamp'])
        del train_data
        gc.collect()
        return df_train
    
    def build_test_set(self, test_users, recall_results, user_last_ts, user_avg_interval):
        """
        构建测试集样本：针对 Test 用户 + 召回的候选集
        注意：测试集没有 Label，且需要推断预测时间戳
        """
        print("【Data】构建测试集 (Test Submission)...")
        test_data = []
        
        # 计算全局平均间隔用于冷启动用户
        non_zero_intervals = [v for v in user_avg_interval.values() if v != 0]
        global_val_interval = np.mean(non_zero_intervals) if non_zero_intervals else 0
        
        for user_id in tqdm(test_users, desc="Test Users"):
            candidates = recall_results.get(user_id, [])
            
            # 如果没有召回结果，为了防止提交文件缺失该用户，需要兜底（通常 Recall 阶段已经处理，这里双重保险）
            if not candidates:
                # 随机或热门兜底 (此处简单跳过，依靠 Recall 类的冷启动逻辑)
                continue
            
            # 推断预测时间点：Last Time + Avg Interval
            if user_id in user_last_ts:
                last_time = user_last_ts[user_id]
                interval = user_avg_interval.get(user_id, 0)
                if interval == 0:
                    interval = global_val_interval
                pred_time = last_time + interval
            else:
                # 极少见的新用户，取当前最大时间戳 + 间隔
                pred_time = max(user_last_ts.values()) + global_val_interval if user_last_ts else 0
            
            for item_id in candidates:
                # Label 设为 -1 或 0，表示未知
                test_data.append([user_id, item_id, 0, pred_time])
                
        df_test = pd.DataFrame(test_data, columns=['user_id', 'article_id', 'label', 'click_timestamp'])
        return df_test

    def run_construction(self, train_log, valid_log, recall_results):
        user_last_ts, user_avg_interval = self._get_train_user_stats(train_log)
        val_df = self.build_validation_set(valid_log, recall_results, user_last_ts, user_avg_interval)
        train_df = self.build_mixed_train_set(train_log, recall_results, user_avg_interval)
        return train_df, val_df