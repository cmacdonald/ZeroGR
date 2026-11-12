"""ZeroGR PyTerrier Retriever Transformer

This script provides a lightweight PyTerrier transformer that wraps the ZeroGR
retrieval logic (the ``newTree`` class defined in ``genir.py``).  It can be used
as a drop‑in first‑stage retriever in a PyTerrier pipeline, for example:

    import pyterrier as pt
    retriever = ZeroGRRetriever(tree_path="tree.pkl", model_name="gpt2")
    results = retriever.transform(pt.get_dataset("vaswani").get_topics())

The transformer expects a pickled ``newTree`` instance (built with the same
tokenizer) and will return a ``pd.DataFrame`` with columns ``qid``, ``docno``
and ``score``.
"""

import os
import pickle
from pathlib import Path
from typing import List

import pyterrier as pt
import pandas as pd
import torch
from transformers import AutoTokenizer

# Import the ``newTree`` implementation from the ZeroGR codebase.
# The path is relative to the repository root.
from genir import newTree


class ZeroGRRetriever(pt.Transformer):
    """PyTerrier transformer that uses a ZeroGR ``newTree`` index.

    Parameters
    ----------
    tree_path: str or Path
        Path to a pickled ``newTree`` object.
    model_name: str, default "gpt2"
        Name of the tokenizer model used when building the tree. The same
        tokenizer must be used for both indexing and retrieval.
    start_id: int, optional
        Token used to indicate the start of a query (defaults to the tokenizer's
        ``bos_token_id`` if available, otherwise ``0``).
    end_id: int, optional
        Token used to indicate the end of a query (defaults to the tokenizer's
        ``eos_token_id`` if available, otherwise ``2``).
    """

    def __init__(
        self,
        tree_path: str | os.PathLike,
        model_name: str = "gpt2",
        start_id: int | None = None,
        end_id: int | None = None,
    ):
        self.tree_path = Path(tree_path)
        if not self.tree_path.is_file():
            raise FileNotFoundError(f"Tree file not found: {self.tree_path}")

        # Load tokenizer – must match the one used when building the index.
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.start_id = start_id if start_id is not None else (self.tokenizer.bos_token_id or 0)
        self.end_id = end_id if end_id is not None else (self.tokenizer.eos_token_id or 2)

        # Load the serialized ``newTree`` instance.
        with open(self.tree_path, "rb") as f:
            self.tree: newTree = pickle.load(f)

        # Sanity‑check that the tree was built with the same special tokens.
        if getattr(self.tree, "start_id", None) != self.start_id or getattr(self.tree, "end_id", None) != self.end_id:
            # The tree may not expose these attributes; we simply warn the user.
            pt.logger.warn(
                "Tokenizer start/end IDs differ from those stored in the tree – "
                "retrieval may be sub‑optimal."
            )

    def transform(self, topics: pd.DataFrame) -> pd.DataFrame:
        """Transform a DataFrame of topics into a ranking.

        The input ``topics`` DataFrame must contain at least the columns ``qid``
        and ``query`` (as used by ``pt.get_dataset``).  For each query the tree
        returns a list of candidate document IDs.  Scores are assigned as the
        inverse rank (``1 / (rank + 1)``) so that higher‑ranked candidates have
        larger scores, which is the convention expected by downstream PyTerrier
        components.
        """
        pt.validate.query_frame(topics, ["query"])
        
        rows: List[dict] = []
        for _, row in topics.iterrows():
            qid = row["qid"]
            query_text = str(row["query"])
            # Tokenise the query using the same tokenizer that built the tree.
            token_ids = self.tokenizer.encode(query_text, add_special_tokens=False)
            # The tree expects a start token at the beginning of the path.
            token_ids = [self.start_id] + token_ids
            # Retrieve candidate document IDs using the tree.
            doc_ids = self.tree(token_ids, token_ids)  # ``newTree.__call__`` expects (batch_id, path)
            # ``doc_ids`` may contain the end token; filter it out.
            doc_ids = [d for d in doc_ids if d != self.end_id]
            # Assign a simple decreasing score based on rank order.
            for rank, doc_id in enumerate(doc_ids):
                rows.append({"qid": qid, "docno": str(doc_id), "score": 1.0 / (rank + 1)}, "rank" : rank)
        # Convert to a DataFrame compatible with PyTerrier.
        return pd.DataFrame(rows)

