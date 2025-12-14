import pandas as pd
import numpy as np
import torch
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from deepctr_torch.inputs import SparseFeat, DenseFeat, get_feature_names
from deepctr_torch.models import DeepFM
from model_train import ModelTrainer
import os

class DeepFMTrainer(ModelTrainer):
    def __init__(self, feature_engineer, params=None, categorical_features=None):
        super().__init__(feature_engineer, params, categorical_features)
        self.params = params if params else {
            'embedding_dim': 8,
            'dnn_hidden_units': (256, 128),
            'dnn_dropout': 0.5,
            'learning_rate': 0.001,
            'batch_size': 1024,
            'epochs': 5,
            'verbose': 2,
            'seed': 2025
        }
        self.encoders = {} # 用于保存 LabelEncoder，预测时需要用到
        self.mms = MinMaxScaler(feature_range=(0, 1))
        
        self.manual_sparse_feats = categorical_features or []
        
        self.manual_dense_feats = [
            'user_hist_click_count', 
            'user_seq_interval',
            'user_click_cat_ratio',
            'article_words_count_rank', 
            'article_hist_ctr', 
            'article_total_clicks',
            'region_avg_ctr',
            'timeliness', 
            'character',
            'emb_sim_last', 
            'emb_sim_max_recentk', 
            'emb_sim_mean_recentk'
        ]

    def _process_features(self, df, is_training=True):
        """
        DeepFM 需要区分 Sparse 和 Dense 特征。
        这里使用简单的启发式规则：
        - object 类型或 unique 数量较少的 int 类型 -> Sparse
        - float 类型 -> Dense
        """
        data = df.copy()
        sparse_features = []
        dense_features = []

        # 简单的特征类型推断，你可以根据 feature_engineer 中的定义手动指定
        valid_cols = set(df.columns) & set(self.feature_cols)
        
        for col in self.manual_sparse_feats:
            if col in valid_cols:
                sparse_features.append(col)
                
        for col in self.manual_dense_feats:
            if col in valid_cols:
                dense_features.append(col)
                
        handled_cols = set(sparse_features) | set(dense_features)
        remaining_cols = valid_cols - handled_cols
        if remaining_cols:
            print(f"[Warning] DeepFM 发现未手动分类的特征，默认归为 Dense: {remaining_cols}")
            for col in remaining_cols:
                dense_features.append(col)
        # 处理 Dense 特征 (归一化)
        # 注意：在实际工程中，Scaler 应该在 fit 阶段保存，在 predict 阶段复用
        # 这里为了简化，假设输入已经大致处理好，或者每次重新 fit (并不严谨，但跑通 demo 可行)
        if dense_features:
            data[dense_features] = data[dense_features].fillna(0)
            if is_training:
              data[dense_features] = self.mms.fit_transform(data[dense_features])
            else:
              data[dense_features] = self.mms.transform(data[dense_features])

        UNK_TOKEN = '<UNK>'
        # 处理 Sparse 特征 (LabelEncoding)
        for feat in sparse_features:
            data[feat] = data[feat].fillna('-1').astype(str)
            if is_training:
                lbe = LabelEncoder()
                # 获取当前所有唯一值，并追加 UNK
                unique_vals = list(data[feat].unique())
                if UNK_TOKEN not in unique_vals:
                    unique_vals.append(UNK_TOKEN)
                
                lbe.fit(unique_vals)
                self.encoders[feat] = lbe
                
                data[feat] = lbe.transform(data[feat])
            else:
                # 预测时处理 unseen values
                lbe = self.encoders[feat]
                # 因为训练时强制 fit 了 UNK，所以这里一定能取到
                if UNK_TOKEN in lbe.classes_:
                    unk_idx = lbe.transform([UNK_TOKEN])[0]
                else:
                    # 极少情况（如训练集只有1个值且正好叫<UNK>），兜底为0
                    unk_idx = 0 

                # 直接 transform 会报错，使用 dict map 不会
                # 为了追求极致性能，mapping 字典可以在 fit 阶段生成并存入 self.encoders_map 中，避免每次 predict 重复构建
                mapping = dict(zip(lbe.classes_, lbe.transform(lbe.classes_)))
                
                # 如果值在 mapping 中则映射，不在则变为 NaN，然后填充为 unk_idx
                data[feat] = data[feat].map(mapping).fillna(unk_idx).astype(int)

        return data, sparse_features, dense_features

    def _train_impl(self, train_df, val_df):
        # 1. 先 Fit Scaler (仅用 Train)
        train_processed, sparse_features, dense_features = self._process_features(train_df, is_training=True)
        # 2. 再 Transform Val (用 Train 的 Scaler)
        val_processed, _, _ = self._process_features(val_df, is_training=False)
        # 3. 计算 Vocab Size (为了简单，这里取两者的并集最大值，或者仅信赖训练集)
        # 这里的实现略微 tricky，为了 deepctr 库方便，我们通常需要全局的 vocab size
        full_df = pd.concat([train_processed, val_processed], axis=0)
        
        feature_columns = [
            SparseFeat(feat, vocabulary_size=full_df[feat].nunique() + 1, embedding_dim=self.params['embedding_dim'])
            for feat in sparse_features
        ] + [
            DenseFeat(feat, 1)
            for feat in dense_features
        ]
        self.feature_columns = feature_columns 

        train_model_input = {name: train_processed[name] for name in self.feature_cols}
        val_model_input = {name: val_processed[name] for name in self.feature_cols}

        # ... 模型初始化与 fit 代码 ...
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        model = DeepFM(linear_feature_columns=feature_columns, dnn_feature_columns=feature_columns,
                       dnn_hidden_units=self.params['dnn_hidden_units'], dnn_dropout=self.params['dnn_dropout'],
                       task='binary', device=device, seed=self.params['seed'])
                       
        model.compile(optimizer=torch.optim.Adam(model.parameters(), lr=self.params['learning_rate']),
                      loss='binary_crossentropy', metrics=['binary_crossentropy', 'auc'])

        model.fit(train_model_input, train_df[self.col_label].values,
                  batch_size=self.params['batch_size'], epochs=self.params['epochs'], verbose=self.params['verbose'],
                  validation_data=(val_model_input, val_df[self.col_label].values))
        return model

    def predict(self, df):
        # 1. 预处理 (使用训练时保存的 encoder)
        df_processed, _, _ = self._process_features(df, is_training=False)
        
        # 2. 构造输入
        pred_input = {name: df_processed[name] for name in self.feature_cols}
        
        # 3. 预测 (返回的是概率值，可以直接用于排序)
        pred_ans = self.model.predict(pred_input, batch_size=256)
        
        # Flatten array
        return pred_ans.flatten()
    
    def save_model(self, path):
        """保存模型权重及预处理所需的辅助对象"""
        dir_name = os.path.dirname(path)
        if not os.path.exists(dir_name) and dir_name != '':
            os.makedirs(dir_name)
            
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'encoders': self.encoders,   # 必须保存，用于处理 Sparse 特征
            'mms': self.mms,             # 必须保存，用于处理 Dense 特征
            'feature_cols': self.feature_cols,
            'feature_columns': self.feature_columns, # DeepCTR 的特征配置对象
            'params': self.params
        }
        torch.save(checkpoint, path)
        print(f"[DeepFM] 模型已保存到 {path}")

    def load_model(self, path):
        """加载模型"""
        checkpoint = torch.load(path)
        
        # 恢复预处理对象
        self.encoders = checkpoint['encoders']
        self.mms = checkpoint['mms']
        self.feature_cols = checkpoint['feature_cols']
        self.feature_columns = checkpoint['feature_columns']
        self.params = checkpoint['params']
        
        # 重新构建模型结构 (结构必须与训练时一致)
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = DeepFM(linear_feature_columns=self.feature_columns, 
                            dnn_feature_columns=self.feature_columns,
                            dnn_hidden_units=self.params['dnn_hidden_units'], 
                            dnn_dropout=self.params['dnn_dropout'],
                            task='binary', device=device, seed=self.params['seed'])
        
        # 3. 加载权重
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval() # 切换到评估模式
        print(f"[DeepFM] 模型从 {path} 成功加载")