# feature_engineer/emb_sim.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional


@dataclass
# 等价于
# def __init__(self, emb_sim_dict: Optional[Dict[int, Dict[int, float]]] = None):
#    self.emb_sim_dict = emb_sim_dict
class EmbeddingSimilarity:
    """
    从 TopK 相似度字典中查两篇文章的相似度（双向兜底）。
    emb_sim_dict: Dict[article_id, Dict[other_article_id, sim_score]]
    """
    emb_sim_dict: Optional[Dict[int, Dict[int, float]]] = None

    def score(self, a: int, b: int) -> float:
        if self.emb_sim_dict is None:
            return 0.0

        d = self.emb_sim_dict.get(int(a))
        if d is not None:
            s = d.get(int(b))
            if s is not None:
                return float(s)

        d2 = self.emb_sim_dict.get(int(b))
        if d2 is not None:
            s = d2.get(int(a))
            if s is not None:
                return float(s)

        return 0.0
