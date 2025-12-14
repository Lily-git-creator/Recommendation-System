from model_train import ModelTrainer
import catboost as cb
import os

class CatBoostTrainer(ModelTrainer):
    def __init__(self, feature_engineer, params=None, categorical_features=None):
        super().__init__(feature_engineer, params, categorical_features)
        self.params = params if params else {
            'loss_function': 'YetiRank',
            'iterations': 1000,
            'learning_rate': 0.05,
            'depth': 6,
            'random_seed': 2025,
            'verbose': 100,
            'eval_metric': 'NDCG:top=5',
            'task_type': 'GPU'
        }

    def _train_impl(self, train_df, val_df):
        # 筛选出有效的类别特征
        curr_cats = [c for c in self.categorical_features if c in self.feature_cols]
        print(f"[CatBoost] 使用类别特征: {curr_cats}")
        
        train_pool = cb.Pool(
            data=train_df[self.feature_cols],
            label=train_df[self.col_label],
            group_id=train_df[self.col_user],
            cat_features=curr_cats
        )
        
        val_pool = cb.Pool(
            data=val_df[self.feature_cols],
            label=val_df[self.col_label],
            group_id=val_df[self.col_user],
            cat_features=curr_cats
        )

        model = cb.CatBoostRanker(**self.params)
        model.fit(
            train_pool,
            eval_set=val_pool,
            early_stopping_rounds=100,
            plot=False,
            metric_period=50
        )
        return model

    def predict(self, df):
        # CatBoost 可以直接处理 DataFrame
        return self.model.predict(df[self.feature_cols])
    
    def save_model(self, path):
        dir_name = os.path.dirname(path)
        if not os.path.exists(dir_name) and dir_name != '':
            os.makedirs(dir_name)
        # CatBoost 通常保存为 cbm 格式
        self.model.save_model(path)
        print(f"[CatBoost] 模型已成功保存到 {path}")

    def load_model(self, path):
        self.model = cb.CatBoostRanker()
        self.model.load_model(path)
        print(f"[CatBoost] 模型已从 {path} 成功加载")