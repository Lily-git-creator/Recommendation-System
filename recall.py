import pandas as pd
import numpy as np
from tqdm import tqdm
import collections
import math
import gc
import pickle
import os
from gensim.models import Word2Vec

class MultiRecall:
    def __init__(self, trn_path, tst_path, emb_path, click_log_df=None, cache_dir='./cache'):
        self.trn_path = trn_path
        self.tst_path = tst_path
        self.emb_path = emb_path
        self.click_log_df = click_log_df
        self.cache_dir = cache_dir  # 新增缓存目录
        
        # 确保缓存目录存在
        if not os.path.exists(self.cache_dir):
            os.makedirs(self.cache_dir)
            
        self.user_item_time_dict = collections.defaultdict(list)
        self.i2i_sim = {}
        self.emb_sim = {}
        self.final_sim = {}
        self.user_info_dict = {}
        self.region_topk_dict = {}
        self.device_topk_dict = {}
        self.topk_click = []
        
    def _save_cache(self, obj, name):
        """辅助函数：保存缓存"""
        path = os.path.join(self.cache_dir, f'{name}.pkl')
        print(f"【Cache】正在保存 {name} 到 {path} ...")
        with open(path, 'wb') as f:
            pickle.dump(obj, f)
            
    def _load_cache(self, name):
        """辅助函数：加载缓存"""
        path = os.path.join(self.cache_dir, f'{name}.pkl')
        if os.path.exists(path):
            print(f"【Cache】发现缓存文件 {path}，正在加载...")
            with open(path, 'rb') as f:
                return pickle.load(f)
        return None

    def load_and_preprocess(self):
        # 预处理通常较快，且涉及许多类属性的初始化，建议每次都运行，或者单独把复杂的大字典缓存
        # 这里为了保证类状态完整，保留原始逻辑
        if self.click_log_df is not None:
            print("【Recall】使用传入的点击日志数据...")
            all_click = self.click_log_df.copy()
        else:
            print("【Recall】读取数据中...")
            trn_df = pd.read_csv(self.trn_path)
            tst_df = pd.read_csv(self.tst_path)
            trn_df['origin'] = 'train'
            tst_df['origin'] = 'test'
            all_click = pd.concat([trn_df, tst_df], axis=0)
        
        print("【Recall】数据排序与序列构建...")
        all_click = all_click.sort_values(by=['user_id', 'click_timestamp'])
        
        for user, item, time_stamp in tqdm(all_click[['user_id', 'click_article_id', 'click_timestamp']].values):
            if pd.isna(item) or pd.isna(time_stamp):
                continue
            self.user_item_time_dict[user].append((int(item), float(time_stamp)))
            
        self._build_profile_and_hot(all_click)
        self.all_click = all_click

    def _build_profile_and_hot(self, all_click):
        user_meta_df = all_click.groupby('user_id').agg({
            'click_region': 'last',
            'click_deviceGroup' : 'last'
        }).reset_index()
        
        for _, row in user_meta_df.iterrows():
            self.user_info_dict[row['user_id']] = {
                'region': row['click_region'],
                'device': row['click_deviceGroup']
            }
        # 地区热门
        region_hot = all_click.groupby(['click_region', 'click_article_id'])['user_id'].count().reset_index()
        region_hot.sort_values(['click_region', 'user_id'], ascending=[True, False], inplace=True)
        self.region_topk_dict = region_hot.groupby('click_region')['click_article_id'].apply(lambda x: x.head(50).tolist()).to_dict()
        
        # 设备热门
        device_hot = all_click.groupby(['click_deviceGroup', 'click_article_id'])['user_id'].count().reset_index()
        device_hot.sort_values(['click_deviceGroup', 'user_id'], ascending=[True, False], inplace=True)
        self.device_topk_dict = device_hot.groupby('click_deviceGroup')['click_article_id'].apply(lambda x: x.head(50).tolist()).to_dict()
        
        # 全局热门
        self.topk_click = all_click['click_article_id'].value_counts().index[:50].values

    def get_item_sim_list(self):
        # 缓存检查
        cached_sim = self._load_cache('i2i_sim_matrix')
        if cached_sim is not None:
            self.i2i_sim = cached_sim
            return
        
        print("【Recall】计算行为相似度 (ItemCF)...")
        item_cnt = collections.defaultdict(int)
        
        for user, item_time_list in tqdm(self.user_item_time_dict.items()):
            for loc1, (i, i_click_time) in enumerate(item_time_list):
                item_cnt[i] += 1
                self.i2i_sim.setdefault(i, {})
                for loc2, (j, j_click_time) in enumerate(item_time_list):
                    if i == j: continue
                    time_diff = abs(i_click_time - j_click_time)
                    w_time = 1 / (1 + time_diff * 0.00000001) 
                    w_user = 1 / math.log(1 + len(item_time_list))
                    self.i2i_sim[i].setdefault(j, 0)
                    self.i2i_sim[i][j] += w_time * w_user

        print("【Recall】归一化 ItemCF 矩阵...")
        for i, related_items in tqdm(self.i2i_sim.items()):
            for j, wij in related_items.items():
                self.i2i_sim[i][j] = wij / math.sqrt(item_cnt[i] * item_cnt[j])
        
        # 缓存
        self._save_cache(self.i2i_sim, 'i2i_sim_matrix')

    def get_emb_sim(self, topk=20):
        # 缓存检查
        cached_sim = self._load_cache('emb_sim_matrix')
        if cached_sim is not None:
            self.emb_sim = cached_sim
            return
        
        print("【Recall】计算 Embedding 相似度...")
        emb_df = pd.read_csv(self.emb_path)
        article_ids = emb_df['article_id'].values
        emb_cols = [x for x in emb_df.columns if 'emb' in x]
        embeddings = emb_df[emb_cols].values
        
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1e-10 
        normalized_embeddings = embeddings / norms
        
        for i in tqdm(range(len(embeddings))):
            sim_scores = np.dot(normalized_embeddings[i].reshape(1, -1), normalized_embeddings.T)[0]
            top_k_idx = sim_scores.argsort()[-(topk+1):-1][::-1]
            current_article_id = article_ids[i]
            self.emb_sim[current_article_id] = {}
            for idx in top_k_idx:
                self.emb_sim[current_article_id][article_ids[idx]] = float(sim_scores[idx])
        
        # 缓存
        self._save_cache(self.emb_sim, 'emb_sim_matrix')

    def merge_sim_dict(self, alpha=0.2):
        print("【Recall】融合相似度矩阵...")
        # 辅助归一化函数
        def normalize(sim_dict):
            max_val = 0
            for item, rels in sim_dict.items():
                if rels: max_val = max(max_val, max(rels.values()))
            if max_val > 0:
                for item in sim_dict:
                    for rel in sim_dict[item]:
                        sim_dict[item][rel] /= max_val
            return sim_dict
          
        self.i2i_sim = normalize(self.i2i_sim)
        
        all_items = set(self.i2i_sim.keys()) | set(self.emb_sim.keys())
        for item in tqdm(all_items):
            self.final_sim[item] = {}
            rel_i2i = self.i2i_sim.get(item, {})
            rel_emb = self.emb_sim.get(item, {})
            all_related = set(rel_i2i.keys()) | set(rel_emb.keys())
            
            for related in all_related:
                score_i2i = rel_i2i.get(related, 0)
                score_emb = rel_emb.get(related, 0)
                self.final_sim[item][related] = (1 - alpha) * score_i2i + alpha * score_emb

    def _sim_recall(self, user_id, topk=250):
        """相似度融合召回 (ItemCF + Embedding)"""
        user_hist = self.user_item_time_dict.get(user_id, [])
        user_hist_set = {x[0] for x in user_hist}
        item_rank = {}
        for loc, (i, _) in enumerate(user_hist):
            if i in self.final_sim:
                for j, wij in self.final_sim[i].items():
                    if j in user_hist_set: continue
                    # 引入时间衰减
                    loc_weight = (0.9 ** (len(user_hist) - 1 - loc))
                    item_rank[j] = item_rank.get(j, 0) + wij * loc_weight
        return [x[0] for x in sorted(item_rank.items(), key=lambda x: x[1], reverse=True)[:topk]]

    def _w2v_recall(self, user_id, topk=200):
        """Word2Vec 序列召回"""
        user_hist = self.user_item_time_dict.get(user_id, [])
        if not user_hist or self.w2v_model is None:
            return []
        
        last_item = str(user_hist[-1][0])
        user_hist_set = {x[0] for x in user_hist}
        
        if last_item not in self.w2v_model.wv:
            return []

        # 召回稍多一点用于去重
        sim_items = self.w2v_model.wv.most_similar(last_item, topn=topk + 60)
        recall_items = []
        for item, _ in sim_items:
            item_int = int(item)
            if item_int not in user_hist_set:
                recall_items.append(item_int)
            if len(recall_items) >= topk:
                break
        return recall_items

    def _cold_start_recall(self, user_id, topk=50, exclude_set=set()):
        """3. 冷启动/热门补充召回"""
        user_meta = self.user_info_dict.get(user_id, {})
        u_region = user_meta.get('region')
        u_device = user_meta.get('device')
        
        res = []
        # 优先级：地区热门 -> 设备热门 -> 全局热门
        sources = []
        if u_region in self.region_topk_dict: sources.append(self.region_topk_dict[u_region])
        if u_device in self.device_topk_dict: sources.append(self.device_topk_dict[u_device])
        sources.append(self.topk_click)
        
        for src in sources:
            for item in src:
                if item not in exclude_set and item not in res:
                    res.append(item)
                if len(res) >= topk: return res
        return res

    def run_recall(self, target_users=None, rule_name=None):
        """主执行函数：混合策略"""
        recall_res_name = f'final_recall_result_{rule_name}_500'
        cached_results = self._load_cache(recall_res_name)
        if cached_results is not None:
            return cached_results

        # 准备数据与模型
        print("【Recall】加载数据与 W2V 模型...")
        try:
            self.w2v_model = Word2Vec.load("w2v_model.bin")
        except:
            print("Warning: W2V模型加载失败，将跳过该渠道召回")

        self.load_and_preprocess()
        self.get_item_sim_list()
        self.get_emb_sim()
        self.merge_sim_dict()

        if target_users is None:
            target_users = list(self.user_item_time_dict.keys())

        final_recall = {}
        for user in tqdm(target_users, desc="Mixed Recalling"):
            user_hist_set = {x[0] for x in self.user_item_time_dict.get(user, [])}
            
            # 1. 相似度召回 (250)
            sim_res = self._sim_recall(user, topk=250)
            
            # 2. W2V召回 (200) - 需避开相似度已召回的
            w2v_res = self._w2v_recall(user, topk=200)
            w2v_res = [i for i in w2v_res if i not in sim_res][:200]
            
            # 3. 冷启动召回 (50) - 需避开已召回的所有
            already_recalled = set(sim_res) | set(w2v_res) | user_hist_set
            cold_res = self._cold_start_recall(user, topk=50, exclude_set=already_recalled)
            
            # 合并结果，保证顺序
            combined = sim_res + w2v_res + cold_res
            final_recall[user] = combined
            
        self._save_cache(final_recall, recall_res_name)
        return final_recall