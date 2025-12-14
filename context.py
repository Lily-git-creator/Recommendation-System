# feature_engineer/context.py
import pandas as pd
from typing import Dict, Any, Optional

class ContextResolver:
    def __init__(self, context_cols):
        self.context_cols = list(context_cols)
        self.user_top_context_map: Dict[int, Dict[str, Any]] = {}

    def build_user_top_context_map(self, df: pd.DataFrame):
        self.user_top_context_map = {}
        if df is None or df.empty:
            return
        exist_cols = [c for c in self.context_cols if c in df.columns]
        if not exist_cols:
            return
    
        for col in exist_cols:
            group = df.groupby(["user_id", col], dropna=False).size().reset_index(name="cnt")
            if group.empty:
                continue
            idxmax = group.groupby("user_id")["cnt"].idxmax()
            top = group.loc[idxmax, ["user_id", col]]
            for uid, val in top.itertuples(index=False, name=None):
                self.user_top_context_map.setdefault(int(uid), {})[col] = val

    def resolve(self, user_id: int, row_ctx: Dict[str, Any], label: Optional[int], is_train: bool) -> Dict[str, Any]:
        row_ctx = row_ctx or {}
        try:
            lab = None if label is None or not is_train else int(label)
        except Exception:
            lab = None

        if lab == 1:
            return row_ctx

        if lab == 0:
            user_top = self.user_top_context_map.get(int(user_id), {})
            resolved = {}
            for c in self.context_cols:
                resolved[c] = user_top.get(c, row_ctx.get(c, None))
            return resolved

        return row_ctx
