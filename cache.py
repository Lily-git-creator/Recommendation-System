# feature_engineer/cache.py
import os
import pandas as pd


class RTFeatureCache:
    """
    缓存：
    """

    def __init__(self, cache_dir: str, enabled: bool = True):
        self.enabled = bool(enabled)
        self.cache_dir = cache_dir
        if self.enabled:
            os.makedirs(self.cache_dir, exist_ok=True)

    def get_path(self, filename: str) -> str:
        """
        filename: 例如 "train_features.pkl"
        """
        return os.path.join(self.cache_dir, filename)

    def exists(self, filename: str) -> bool:
        if not self.enabled:
            return False
        return os.path.exists(self.get_path(filename))

    def load(self, filename: str):
        """
        若文件存在则返回 DataFrame，否则返回 None
        """
        if not self.enabled:
            return None

        path = self.get_path(filename)
        if not os.path.exists(path):
            return None

        try:
            print(f"【RTFeatureCache】加载缓存: {path}")
            return pd.read_pickle(path)
        except Exception as e:
            print(f"【RTFeatureCache】加载失败，忽略缓存: {e}")
            return None

    def save(self, filename: str, df: pd.DataFrame):
        if not self.enabled:
            return
        path = self.get_path(filename)
        try:
            df.to_pickle(path)
            print(f"【RTFeatureCache】写入缓存: {path}")
        except Exception as e:
            print(f"【RTFeatureCache】写入失败: {e}")
