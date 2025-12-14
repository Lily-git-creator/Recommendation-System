from model_train import ModelTrainer
import xgboost as xgb
import os

class XGBoostTrainer(ModelTrainer):
    def __init__(self, feature_engineer, params=None, categorical_features=None):
        super().__init__(feature_engineer, params, categorical_features)
        self.params = params if params else {
            'objective': 'rank:ndcg',
            'learning_rate': 0.05,
            'max_depth': 6,
            'eval_metric': 'ndcg@5',
            'seed': 2025,
            'tree_method': 'hist',
            'device': 'cuda'
        }
        if self.categorical_features:
            self.params['enable_categorical'] = True
            
    def _convert_to_category(self, df):
        """辅助函数：将指定列转为 category 类型"""
        df_copy = df.copy()
        curr_cats = [c for c in self.categorical_features if c in self.feature_cols]
        for col in curr_cats:
            df_copy[col] = df_copy[col].astype('category')
        return df_copy

    def _train_impl(self, train_df, val_df):
        # 1. 获取 Group 信息
        train_group = self._get_group_info(train_df)
        val_group = self._get_group_info(val_df)
        
        train_df_cat = self._convert_to_category(train_df)
        val_df_cat = self._convert_to_category(val_df)
        
        # 2. 构建 DMatrix (XGBoost 必需)
        dtrain = xgb.DMatrix(train_df_cat[self.feature_cols], label=train_df_cat[self.col_label])
        dtrain.set_group(train_group)
        
        dvalid = xgb.DMatrix(val_df_cat[self.feature_cols], label=val_df_cat[self.col_label])
        dvalid.set_group(val_group)

        # 3. 训练
        model = xgb.train(
            self.params,
            dtrain,
            num_boost_round=1000,
            evals=[(dtrain, 'train'), (dvalid, 'valid')],
            early_stopping_rounds=100,
            verbose_eval=50
        )
        return model

    def predict(self, df):
        # XGBoost 预测需要转为 DMatrix
        # 注意：预测时不需要 label 和 group
        df_cat = self._convert_to_category(df)
        dtest = xgb.DMatrix(df_cat[self.feature_cols])
        return self.model.predict(dtest)
    
    def save_model(self, path):
        dir_name = os.path.dirname(path)
        if not os.path.exists(dir_name) and dir_name != '':
            os.makedirs(dir_name)
        # XGBoost 推荐保存为 json
        self.model.save_model(path)
        print(f"[XGBoost] 模型已成功保存到 {path}")

    def load_model(self, path):
        # 预测时需要先初始化一个 Booster
        self.model = xgb.Booster()
        self.model.load_model(path)
        print(f"[XGBoost] 模型已从 {path} 成功加载")