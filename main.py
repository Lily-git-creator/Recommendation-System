import pandas as pd
import numpy as np
import warnings
import os
import gc
from model_train import ModelTrainer
from LightGBM import LightGBMTrainer
from XGBoost import XGBoostTrainer
from CatBoost import CatBoostTrainer
from DeepFM import DeepFMTrainer

# 忽略 pandas 的一些警告
warnings.filterwarnings('ignore')

from recall import MultiRecall
from data_construct import DataConstructor
from feature_engineer import FeatureEngineer
from model_train import ModelTrainer

IS_TRAIN = True

# 路径配置
DATA_DIR = './data/'
TRN_PATH = os.path.join(DATA_DIR, 'train_click_log_cleaned.csv')
TST_PATH = os.path.join(DATA_DIR, 'testA_click_log_cleaned.csv')
TST_PATH_ORI = os.path.join(DATA_DIR, 'testA_click_log.csv')
ART_PATH = os.path.join(DATA_DIR, 'articles.csv')
EMB_PATH = os.path.join(DATA_DIR, 'articles_emb.csv')

def load_base_data():
    """统一加载基础数据，避免在每个类里重复读取"""
    print("【Main】正在加载数据...")
    trn_df = pd.read_csv(TRN_PATH)
    tst_df = pd.read_csv(TST_PATH)
    
    # 标记来源（Recall 需要用到）
    trn_df['origin'] = 'train'
    tst_df['origin'] = 'test'
    
    # 合并全量日志
    click_log = pd.concat([trn_df, tst_df], axis=0, ignore_index=True)
    
    # 检查并修正列名：如果是 article_id，重命名为 click_article_id
    if 'article_id' in click_log.columns and 'click_article_id' not in click_log.columns:
        print("【Main】检测到 article_id，正在重命名为 click_article_id...")
        click_log = click_log.rename(columns={'article_id': 'click_article_id'})
    
    click_log = click_log.sort_values(['user_id', 'click_timestamp'])
    
    articles_info = pd.read_csv(ART_PATH)
    articles_emb = pd.read_csv(EMB_PATH)
    
    return click_log, articles_info, articles_emb

CATEGORICAL_COLS = [
    'category_id',
    'user_last_cat', 
    'cat_match',
    'click_environment', 
    'click_deviceGroup', 
    'click_os', 
    'click_country', 
    'click_region', 
    'click_referrer_type'
]

def main():
    # 准备数据
    click_log, articles_info, articles_emb = load_base_data()
    
    # ================= 阶段一：特征工程 (Feature Engineering) =================
    print("\n" + "="*30 + " 阶段一：特征工程 " + "="*30)
    # 确保数据按 User 和 Time 严格排序
    click_log = click_log.sort_values(by=['user_id', 'click_timestamp'])
    is_last_click_mask = ~click_log.duplicated(subset=['user_id'], keep='last')
    
    user_counts = click_log['user_id'].value_counts()
    valid_user_ids = set(user_counts[user_counts > 1].index)
    final_valid_mask = is_last_click_mask & click_log['user_id'].isin(valid_user_ids)
    valid_log = click_log[final_valid_mask].copy()
    train_log = click_log[~final_valid_mask].copy()
    # 这里的特征为动态特征
    fe_partial = FeatureEngineer(train_log, articles_info)
    
    # ================= 阶段二：多路召回 (Recall) =================
    print("\n" + "="*30 + " 阶段二：多路召回 " + "="*30)
    # 召回基于训练集信息
    recall_system = MultiRecall(TRN_PATH, TST_PATH, EMB_PATH, click_log_df=train_log)
    # 分别对训练集和验证集进行召回
    recall_train = recall_system.run_recall(target_users=train_log['user_id'].unique(), rule_name='train')
    recall_valid = recall_system.run_recall(target_users=valid_log['user_id'].unique(), rule_name='valid')
    
    gc.collect()
    
    # ================= 阶段三：构造样本 (Data Construction) =================
    print("\n" + "="*30 + " 阶段三：构造样本 " + "="*30)
    constructor = DataConstructor(TRN_PATH, TST_PATH, ART_PATH, click_log_df=click_log)
    # 样本的构造需要召回结果
    recall_results = {**recall_train, **recall_valid}
    train_df, val_df = constructor.run_construction(train_log, valid_log, recall_results)
    
    print(f"训练集: {train_df.shape}, 验证集: {val_df.shape}")
    gc.collect()

   # ================= 阶段四：多模型训练与融合 (Ensemble) =================
    print("\n" + "="*30 + " 阶段四：多模型训练与融合 " + "="*30)
    
    # 使用 dummy trainer 确保所有模型预测的数据行顺序一致
    dummy_trainer = LightGBMTrainer(fe_partial) 
    
    train_df_ready = dummy_trainer._prepare_data(train_df, is_train=True)
    val_df_ready = dummy_trainer._prepare_data(val_df, is_train=False)
    
    # 定义要融合的模型配置
    # 格式: (模型名称, Trainer类, 融合权重)
    models_config = [
        ('LightGBM', LightGBMTrainer, 0.30, '.txt'),
        ('XGBoost',  XGBoostTrainer,  0.25, '.json'),
        ('CatBoost', CatBoostTrainer, 0.25, '.cbm'),
        ('DeepFM',   DeepFMTrainer,   0.20, '.pth')  # 新增 DeepFM
    ]
    
    # 用于存储各模型的预测结果
    ensemble_preds = np.zeros(len(val_df_ready))
    MODEL_SAVE_DIR = './saved_models/'
    if not os.path.exists(MODEL_SAVE_DIR):
        os.makedirs(MODEL_SAVE_DIR)
    
    for name, TrainerClass, weight, suffix in models_config:
        print(f"\n>>> 正在运行 {name} (权重：{weight})...")
        
        # 初始化 Trainer
        trainer = TrainerClass(fe_partial, categorical_features=CATEGORICAL_COLS)
        
        # 训练
        # 注意：DeepFM 内部会处理 Embedding，所以传入 raw 的 train_df 是可以的
        # 但是为了保证 sort 顺序一致，最好尽量使用 sort 逻辑一致的数据
        # 这里为了稳妥，train 阶段我们传原始 df，predict 阶段传 ready df (确保行对齐)
        model_path = os.path.join(MODEL_SAVE_DIR, f"{name}_model{suffix}")
        
        if IS_TRAIN:
            print(f"[模式：训练] 开始训练...")
            trainer.train(train_df_ready, val_df_ready, is_prepared=True)
            trainer.save_model(model_path)
        else:
            print(f"[模式：评估] 正在加载模型：{model_path}")
            if os.path.exists(model_path):
                trainer.load_model(model_path)
            else:
                raise FileNotFoundError(f"未找到模型文件: {model_path}，请先设置 IS_TRAIN=True 进行训练。")

        # 获取用于融合的预测分
        # 关键点：必须使用 val_df_ready 以保证与 ensemble_preds 的行号对应
        preds = trainer.predict(val_df_ready)
        
        # DeepFM 输出是概率(0~1)，而 LGBM/XGB 输出可能是 logit 或未校准的分数
        # 归一化能让它们在同一量级
        preds = (preds - preds.min()) / (preds.max() - preds.min() + 1e-9)
        
        # 加权累加
        ensemble_preds += preds * weight
        
        # 预测验证集
        print(f">>> 正在评估单个模型: {name}")
        try:
            single_score = trainer.evaluate(val_df_ready, top_k=5, is_prepared=True)
            print(f"    {name} MRR@5: {single_score:.5f}")
        except Exception as e:
            print(f"    {name} Evaluation skipped due to data mismatch: {e}")
        
        # 内存清理
        del trainer
        gc.collect()

    # ================= 阶段五：评估融合效果 =================
    print("\n" + "="*30 + " Stage 5: Ensemble Evaluation " + "="*30)
    
    val_df_ensemble = val_df_ready.copy()
    val_df_ensemble['pred_score'] = ensemble_preds
    
    def calculate_mrr(df, top_k=5):
        df = df.sort_values(by=['user_id', 'pred_score'], ascending=[True, False])
        df_topk = df.groupby('user_id').head(top_k).copy()
        df_topk['rank'] = df_topk.groupby('user_id').cumcount() + 1
        hits = df_topk[df_topk['label'] == 1].copy()
        hits['reciprocal_rank'] = 1 / hits['rank']
        return hits['reciprocal_rank'].sum() / df['user_id'].nunique()

    final_score = calculate_mrr(val_df_ensemble, top_k=5)
    print(f"========================================")
    print(f"Ensemble MRR@5 Score: {final_score:.5f}")
    print(f"========================================")
    
    # ================= 阶段六：生成提交文件 (Submission) =================
    print("\n" + "="*30 + " 阶段六：生成提交文件 " + "="*30)
    
    # 1. 确定测试用户
    # TST_PATH 在 main.py 开头已定义
    tst_click = pd.read_csv(TST_PATH_ORI)
    test_users = tst_click['user_id'].unique()
    print(f"测试集用户数量: {len(test_users)}")
    
    # 2. 对测试集用户进行召回
    # 注意：recall_system 已经利用全量数据初始化过，直接调用即可
    print(">>> 正在对测试集进行召回...")
    recall_test = recall_system.run_recall(target_users=test_users, rule_name='test_submission')
    
    # 3. 构造测试集特征样本
    # 获取用户最后点击时间和平均间隔 (利用全量 click_log)
    user_last_ts, user_avg_interval = constructor._get_train_user_stats(click_log)
    test_df_raw = constructor.build_test_set(test_users, recall_test, user_last_ts, user_avg_interval)
    
    print(f"测试集样本构建完成: {test_df_raw.shape}")
    
    # 4. 数据准备 (Data Prepare) - 计算特征
    # 使用 dummy trainer 的逻辑来计算特征，保持一致性
    print(">>> 正在计算测试集特征...")
    test_df_ready = dummy_trainer._prepare_data(test_df_raw, is_train=False)
    
    # 5. 融合预测 (Ensemble Prediction)
    test_ensemble_preds = np.zeros(len(test_df_ready))
    
    for name, TrainerClass, weight, suffix in models_config:
        model_path = os.path.join(MODEL_SAVE_DIR, f"{name}_model{suffix}")
        print(f">>> 使用 {name} 模型预测测试集...")
        
        # 初始化一个新的 Trainer
        trainer = TrainerClass(fe_partial, categorical_features=CATEGORICAL_COLS)
        
        # 加载训练好的模型
        if os.path.exists(model_path):
            trainer.load_model(model_path)
        else:
            print(f"[Warning] {model_path} 不存在，跳过该模型。")
            continue
            
        # 预测
        preds = trainer.predict(test_df_ready)
        
        # 归一化 (MinMax) - 这一步很重要，因为不同模型的输出数值范围不同
        _min, _max = preds.min(), preds.max()
        if _max - _min > 1e-9:
             preds_norm = (preds - _min) / (_max - _min)
        else:
             preds_norm = preds # 避免除零
             
        test_ensemble_preds += preds_norm * weight
        
        del trainer
        gc.collect()

    # 6. 生成最终结果表格
    print(">>> 正在格式化提交结果...")
    
    # 将分数赋回 dataframe
    test_df_ready['pred_score'] = test_ensemble_preds
    
    # 只需要 user_id, article_id, pred_score
    submit_df = test_df_ready[['user_id', 'article_id', 'pred_score']].copy()
    
    # 排序：User 升序，Score 降序
    submit_df = submit_df.sort_values(by=['user_id', 'pred_score'], ascending=[True, False])
    
    # 取 Top 5
    submit_df = submit_df.groupby('user_id').head(5)
    
    # 生成 Rank 列 (1, 2, 3, 4, 5)
    submit_df['rank'] = submit_df.groupby('user_id').cumcount() + 1
    
    # 透视表 (Pivot)：将 Rank 转为列
    final_submission = submit_df.pivot(index='user_id', columns='rank', values='article_id')
    
    # 重命名列名: 1->article_1, 2->article_2 ...
    final_submission.columns = [f'article_{i}' for i in range(1, 6)]
    
    # 重置索引，让 user_id 变回普通列
    final_submission.reset_index(inplace=True)
    
    # 填充缺失值 (虽然逻辑上不应该有，但为了格式安全)
    final_submission = final_submission.fillna(0).astype(int)
    
    # 保存 CSV
    save_path = 'result.csv'
    final_submission.to_csv(save_path, index=False)
    
    print(f"Successfully saved submission file to {save_path}")
    print(final_submission.head())

if __name__ == "__main__":
    main()