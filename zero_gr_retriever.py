"""ZeroGR PyTerrier Retriever Transformer

This script provides a lightweight PyTerrier transformer that wraps the ZeroGR
``newTree`` DocID index (defined in ``genir.py``).  Rather than requiring a
pre-pickled ``newTree`` object, it builds the tree directly from the per-document
DocIDs -- i.e. the ``gist`` files that ``genir.py`` reads, for example::

    doc_ids = read_jsonl("dataset/MAIR-Data/gist_ids/ArguAna/title.jsonl")
    docs = {str(x["id"]): x["gist"] for x in doc_ids}

so you can construct the transformer from the very same list produced by
``read_jsonl()``::

    import pyterrier as pt
    import pandas as pd
    from file_io import read_jsonl
    from zero_gr_retriever import ZeroGRRetriever

    doc_ids = read_jsonl("dataset/MAIR-Data/gist_ids/ArguAna/title.jsonl")
    retriever = ZeroGRRetriever(
        doc_ids=doc_ids,
        model_name="meta-llama/Llama-3.2-1B-Instruct",  # tokenizer used for the DocIDs
        start_id=[128007, 271],   # Llama (see genir.py::eval)
        end_id=128009,            # Llama <|eot_id|> (see genir.py::eval)
    )
    topics = pd.DataFrame([{"qid": "1", "query": "some docid / gist text"}])
    results = retriever.transform(topics)  # columns: qid, docno, score, rank

Notes
-----
* ``newTree.build()`` (as in ``genir.py``) compacts the index so that each
  document is stored at its *shortest unique DocID prefix* terminated by
  ``end_id``.  ``retrieve()`` resolves an input by following its tokens through
  that compacted tree and returning every document whose DocID path ends along
  the walked path.  This is what makes it a *DocID resolver*: feeding it a
  document's DocID/gist returns that document.  A raw search query (which does
  not align with the indexed DocID prefixes) typically yields no hits -- full
  ZeroGR retrieval maps queries to DocIDs with the generative model under the
  tree constraint (see ``genir.py::generate``).
* The tokenizer (``model_name``) must be the one that was used to create the
  DocIDs / build the tree.
"""

import logging
import os
import pickle
from pathlib import Path
from typing import List

import pandas as pd
import pyterrier as pt
from transformers import AutoTokenizer

from file_io import read_jsonl
from genir import newTree

logger = logging.getLogger(__name__)


class ZeroGRRetriever(pt.Transformer):
    """PyTerrier transformer backed by a ZeroGR ``newTree`` DocID index.

    The tree is built in-memory from a list of documents (the ``read_jsonl()``
    output of a ``gist_ids`` file) -- no pickled tree is required.

    Parameters
    ----------
    doc_ids: list of dict, optional
        List of documents, each a mapping with at least ``"id"`` and ``"gist"``
        keys, exactly as produced by ``read_jsonl(".../gist_ids/<task>/...jsonl")``.
        The tree is built from the ``"gist"`` field and each ``"id"`` becomes the
        returned ``docno``.
    gist_path: str or Path, optional
        Convenience alternative to ``doc_ids``: a path to a ``.jsonl`` file whose
        lines are ``{"id": ..., "gist": ...}`` objects.  Loaded via ``read_jsonl``.
    tree_path: str or Path, optional
        Backward-compatible alternative: a path to a *pickled* ``newTree`` object.
        If given, the tree is loaded instead of being built.
    model_name: str, default ``"gpt2"``
        Tokenizer (``AutoTokenizer.from_pretrained``) used to encode DocIDs and
        queries.  Must match the tokenizer used to build the tree / create the
        DocIDs (e.g. ``meta-llama/Llama-3.2-1B-Instruct`` for the Llama pipeline).
    start_id: int or list of int, optional
        Token(s) marking the start of a generated DocID.  Only used by the
        tree's prefix function (``newTree.__call__``); does not affect building or
        ``retrieve()``.  Defaults to the tokenizer's ``bos_token_id`` (or ``0``).
    end_id: int, optional
        Token terminating a DocID.  Used both when building the tree and by
        ``retrieve()``.  Defaults to the tokenizer's ``eos_token_id``.

    Exactly one of ``doc_ids``, ``gist_path`` and ``tree_path`` must be provided.
    """

    def __init__(
        self,
        doc_ids: List[dict] | None = None,
        gist_path: str | os.PathLike | None = None,
        tree_path: str | os.PathLike | None = None,
        model_name: str = "gpt2",
        start_id: int | list[int] | None = None,
        end_id: int | None = None,
    ):
        provided = [
            name
            for name, value in (
                ("doc_ids", doc_ids),
                ("gist_path", gist_path),
                ("tree_path", tree_path),
            )
            if value is not None
        ]
        if len(provided) != 1:
            raise ValueError(
                "Provide exactly one of `doc_ids` (a list of {'id','gist'} dicts "
                "as returned by read_jsonl), `gist_path` (a .jsonl file with those "
                f"dicts), or `tree_path` (a pickled newTree). Got: {provided or 'none'}."
            )

        # Load tokenizer -- must match the one used to build the tree / DocIDs.
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.start_id = start_id if start_id is not None else (self.tokenizer.bos_token_id or 0)
        self.end_id = end_id if end_id is not None else self._single_id(self.tokenizer.eos_token_id, default=2)

        if tree_path is not None:
            path = Path(tree_path)
            if not path.is_file():
                raise FileNotFoundError(f"Tree file not found: {path}")
            with open(path, "rb") as f:
                self.tree: newTree = pickle.load(f)
        else:
            if doc_ids is None:
                doc_ids = read_jsonl(str(gist_path))
            doc_ids = self._validate_docs(doc_ids)
            tree = newTree(start_id=self.start_id, end_id=self.end_id, tokenizer=self.tokenizer)
            stats = tree.build(doc_ids)
            self.tree = tree
            logger.info("Built newTree from %d docs: %s", len(doc_ids), stats)

        # Sanity-check that the special tokens match those stored in the tree.
        if getattr(self.tree, "end_id", None) != self.end_id or getattr(self.tree, "start_id", None) != self.start_id:
            logger.warning(
                "Tokenizer start/end IDs (%s / %s) differ from the tree (%s / %s) -- "
                "retrieval may be sub-optimal.",
                self.start_id,
                self.end_id,
                getattr(self.tree, "start_id", None),
                getattr(self.tree, "end_id", None),
            )

    @staticmethod
    def _single_id(value, default):
        """Normalise a possibly-list ``eos_token_id`` to a single int."""
        if isinstance(value, (list, tuple)):
            return value[-1] if value else default
        return value if value is not None else default

    @staticmethod
    def _validate_docs(doc_ids: List[dict]) -> List[dict]:
        if not doc_ids:
            raise ValueError("No documents to build the tree from.")
        for i, doc in enumerate(doc_ids):
            if "id" not in doc or "gist" not in doc:
                raise ValueError(f"Document #{i} must have 'id' and 'gist' keys; got: {list(doc.keys())}")
        return doc_ids

    def retrieve(self, text: str) -> List[str]:
        """Resolve ``text`` (a DocID/gist or any matching token prefix) to doc IDs.

        The input is tokenised with the tree's tokenizer and followed through the
        compacted ``newTree``; every document whose DocID path terminates along
        the walked path is returned, in first-seen order (deduplicated).  Returns
        an empty list when nothing matches.
        """
        tokens = self.tokenizer.encode(str(text), add_special_tokens=False)
        end_id = self.tree.end_id
        node2doc = self.tree.node2doc

        found: List[str] = []
        seen = set()

        def harvest(node_id: int) -> None:
            pointer = self.tree.id2node(node_id)
            if end_id in pointer:
                end_node = pointer[end_id]
                for doc_id in node2doc.get(end_node, []):
                    if doc_id not in seen:
                        seen.add(doc_id)
                        found.append(doc_id)

        node_id = self.tree.root
        harvest(node_id)
        for token in tokens:
            pointer = self.tree.id2node(node_id)
            if token not in pointer:
                break
            node_id = pointer[token]
            harvest(node_id)
        return found

    def transform(self, topics: pd.DataFrame) -> pd.DataFrame:
        """Transform a frame of topics into a ranking.

        ``topics`` must contain at least ``qid`` and ``query``.  For each row the
        query text is resolved via :meth:`retrieve`; hits are scored with the
        inverse rank (``1 / (rank + 1)``) so downstream PyTerrier components can
        order them by ``score``.
        """
        if not isinstance(topics, pd.DataFrame):
            raise TypeError("topics must be a pandas DataFrame")
        missing = {"qid", "query"} - set(topics.columns)
        if missing:
            raise ValueError(f"topics must contain columns {sorted({'qid','query'})}; missing {sorted(missing)}")

        rows: List[dict] = []
        for _, row in topics.iterrows():
            qid = row["qid"]
            doc_ids = self.retrieve(row["query"])
            for rank, doc_id in enumerate(doc_ids):
                rows.append(
                    {
                        "qid": qid,
                        "docno": str(doc_id),
                        "score": 1.0 / (rank + 1),
                        "rank": rank,
                    }
                )
        return pd.DataFrame(rows, columns=["qid", "docno", "score", "rank"])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build and smoke-test the ZeroGR PyTerrier retriever.")
    parser.add_argument("--gist", default="dataset/MAIR-Data/gist_ids/ArguAna/title.jsonl")
    parser.add_argument("--queries", default="dataset/MAIR-Queries/ArguAna/queries.jsonl")
    parser.add_argument("--model", default="meta-llama/Llama-3.2-1B-Instruct",
                        help="tokenizer matching the one used to create the DocIDs")
    parser.add_argument("--num-queries", type=int, default=3, help="real queries to run")
    parser.add_argument("--num-selftest", type=int, default=5, help="indexed DocIDs to resolve (self-test)")
    parser.add_argument("--top", type=int, default=5)
    args = parser.parse_args()

    # Llama special tokens, matching genir.py::eval (model_type == "Llama").
    llama_start, llama_end = [128007, 271], 128009

    print(f"Loading DocIDs from {args.gist} ...")
    doc_ids = read_jsonl(args.gist)
    print(f"  {len(doc_ids)} docs")

    retriever = ZeroGRRetriever(doc_ids=doc_ids, model_name=args.model,
                                start_id=llama_start, end_id=llama_end)
    print(f"  tree built: {len(retriever.tree.node2doc)} indexed docs "
          f"across {len(retriever.tree.show())} paths")

    # 1) Self-test: resolve a few *indexed* DocIDs (gists) back to their doc id.
    print(f"\n=== Self-test: resolve {args.num_selftest} indexed DocIDs -> docno ===")
    by_id = {str(d["id"]): d for d in doc_ids}
    for doc in doc_ids[: args.num_selftest]:
        res = retriever.retrieve(doc["gist"])
        top = res[: args.top]
        ok = "OK " if str(doc["id"]) in top else "MISS"
        print(f"  [{ok}] gist={doc['gist']!r}")
        print(f"        -> {top}")

    # 2) Run on real queries (raw queries rarely align with DocID prefixes).
    if os.path.exists(args.queries):
        queries = read_jsonl(args.queries)[: args.num_queries]
        topics = pd.DataFrame([{"qid": q["qid"], "query": q["query"]} for q in queries])
        results = retriever.transform(topics)
        print(f"\n=== {args.num_queries} real queries -> hits ===")
        if results.empty:
            print("  (no hits -- raw queries do not match indexed DocID prefixes;")
            print("   full ZeroGR retrieval uses the generative model, see genir.py::generate)")
        for qid, group in results.groupby("qid"):
            group = group.sort_values("score", ascending=False).head(args.top)
            print(f"  [qid={qid}] {len(group)} hit(s): {group['docno'].tolist()}")
