from model_train import ModelTrainer
import lightgbm as lgb
import os

class LightGBMTrainer(ModelTrainer):
    def __init__(self, feature_engineer, params=None, categorical_features=None):
        super().__init__(feature_engineer, params, categorical_features)
        self.params = params if params else {
            'boosting_type': 'gbdt', 'objective': 'lambdarank', 'metric': 'ndcg',
            'learning_rate': 0.05, 'num_leaves': 31,
            'verbose': -1, 'ndcg_eval_at': [5], 'label_gain': [0, 1],
            'random_state': 2025, 'device': 'gpu', 'gpu_platform_id': 0,
            'gpu_device_id': 0
        }

    def _train_impl(self, train_df, val_df):
        # 1. 获取 Group 信息
        train_group = self._get_group_info(train_df)
        val_group = self._get_group_info(val_df)
        
        # 筛选出当前特征列中存在的类别特征
        curr_cats = [c for c in self.categorical_features if c in self.feature_cols]
        print(f"【LightGBM】使用类别特征: {curr_cats}")
        
        # 2. 构建 Dataset
        dtrain = lgb.Dataset(
            train_df[self.feature_cols], 
            label=train_df[self.col_label], 
            group=train_group,
            categorical_feature=curr_cats
        )
        dvalid = lgb.Dataset(
            val_df[self.feature_cols], 
            label=val_df[self.col_label], 
            group=val_group,
            categorical_feature=curr_cats,
            reference=dtrain
        )
        
        # 3. 训练
        model = lgb.train(
            self.params,
            dtrain,
            valid_sets=[dtrain, dvalid],
            num_boost_round=1000,
            callbacks=[
                lgb.early_stopping(100), 
                lgb.log_evaluation(50)
            ]
        )
        return model

    def predict(self, df):
        return self.model.predict(df[self.feature_cols])
    
    def save_model(self, path):
        dir_name = os.path.dirname(path)
        if not os.path.exists(dir_name) and dir_name != '':
            os.makedirs(dir_name)
        self.model.save_model(path)
        print(f"【LightGBM】模型已保存到 {path}")

    def load_model(self, path):
        self.model = lgb.Booster(model_file=path)
        print(f"【LightGBM】模型已从 {path} 成功加载")