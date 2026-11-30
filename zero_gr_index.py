"""ZeroGR PyTerrier indexing pipeline.

This module implements the *indexing* side of ZeroGR as native PyTerrier
components, following the standard artifact pattern (see
https://pyterrier.readthedocs.io/en/stable/extending/indexer_retrieval.html and
``pyterrier_dr``'s ``JPQIndex`` for the same shape):

* :class:`ZeroGRIndexer` -- a ``pt.Indexer`` whose ``index()`` consumes an
  iter-dict of documents, each carrying a ``docno`` and the *generated* DocID
  (gist) for that document.  It writes them to an index directory and returns
  a :class:`ZeroGRIndex`.

* :class:`ZeroGRIndex` -- a ``pt.Artifact`` (a handle to the index on disk,
  **not** a transformer).  It exposes the model-based generative retriever
  (the model + ``newTree``, as in ``genir.py``) via the factory method
  :meth:`ZeroGRIndex.generative_retriever`.

An index is a *directory* containing:

* ``gist_ids.jsonl`` -- one ``{"id", "gist"}`` line per document, in the exact
  format that ``genir.py`` reads;
* ``pt_meta.json`` -- artifact metadata (``type``/``format`` plus the
  tokenizer parameters needed to rebuild the tree).

Typical usage
-------------
::

    import pyterrier as pt
    from zero_gr_index import ZeroGRIndexer

    indexer = ZeroGRIndexer(
        index_path="index/zerogr_arguana",
        model_name="meta-llama/Llama-3.2-1B-Instruct",
        start_id=[128007, 271],   # Llama (see genir.py::eval)
        end_id=128009,            # Llama <|eot_id|>
    )

    # docs_iter yields one dict per document: {'docno': <str>, 'gist': <generated DocID>}
    index = indexer.index(docs_iter)         # writes the index directory

    # model-based generative retrieval (the model + newTree, as in genir.py):
    gen_retriever = index.generative_retriever(model_name="meta-llama/Llama-3.2-1B-Instruct")
    results       = gen_retriever(pt.new.queries("..."))

    # later, in another process:
    from zero_gr_index import ZeroGRIndex
    index = ZeroGRIndex.load("index/zerogr_arguana")
    results = index.generative_retriever(model_name="...")(topics)

Because ``ZeroGRIndex`` is a ``pt.Artifact`` it can be packaged and shared with
``index.build_package()`` / ``index.to_hf()`` / ``index.to_zenodo()``.
"""

import json
import shutil
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union

import pandas as pd
import pyterrier as pt

from file_io import read_jsonl, write_jsonl


class ZeroGRIndex(pt.Artifact):
    """A ZeroGR DocID tree index, stored as a directory on disk.

    This is a ``pt.Artifact``: a handle to index data on disk, and a *factory*
    for the transformer that uses it.  It is deliberately **not** a
    ``pt.Transformer`` -- call :meth:`generative_retriever` to build the
    model-based generative retriever (the model + ``newTree``, as in
    ``genir.py``), then use that in pipelines.

    The index directory contains:

    * ``gist_ids.jsonl`` -- the indexed ``{"id", "gist"}`` pairs
      (the format ``genir.py`` reads);
    * ``pt_meta.json`` -- artifact metadata.

    Create one with :meth:`build` (or via :class:`ZeroGRIndexer`), and load an
    existing one with :meth:`load` or the plain constructor.

    Args:
        path (str | Path): The index directory.
    """

    ARTIFACT_TYPE = "docid_index"
    ARTIFACT_FORMAT = "zerogr"

    # file names inside the index directory
    _META_FN = "pt_meta.json"
    _GIST_FN = "gist_ids.jsonl"

    def __init__(self, path: Union[str, Path]):
        super().__init__(path)
        self.index_path = Path(path)
        self._meta: Optional[Dict[str, Any]] = None

    # -- lazy accessors -------------------------------------------------------
    @property
    def meta(self) -> Dict[str, Any]:
        """The index metadata (``pt_meta.json``), loaded once and cached."""
        if self._meta is None:
            meta_file = self.index_path / self._META_FN
            if not meta_file.exists():
                raise FileNotFoundError(
                    f"not a ZeroGR index: {self.index_path} (missing {self._META_FN})"
                )
            with open(meta_file, encoding="utf-8") as f:
                self._meta = json.load(f)
        return self._meta

    @property
    def gist_path(self) -> Path:
        """Path of the indexed ``{"id","gist"}`` jsonl inside the index directory."""
        return self.index_path / self._GIST_FN

    @property
    def doc_count(self) -> int:
        """Number of indexed (docno, gist) pairs."""
        return int(self.meta["doc_count"])

    def __len__(self) -> int:
        return self.doc_count

    # -- construction ---------------------------------------------------------
    @classmethod
    def build(
        cls,
        path: Union[str, Path],
        docs: Iterable[Dict[str, str]],
        model_name: str = "gpt2",
        start_id: Optional[object] = None,
        end_id: Optional[int] = None,
        mode: str = "create",
    ) -> "ZeroGRIndex":
        """Create a ZeroGR index at ``path`` from a collection of DocID pairs.

        Args:
            path: The index directory to create.
            docs: An iterable of ``{"id": <docno>, "gist": <generated DocID>}``
                dicts (the ``read_jsonl()`` format).
            model_name: Tokenizer used to build the tree; must match the one
                used to create the DocIDs.
            start_id: Token(s) marking the start of a DocID.
            end_id: Token terminating a DocID.
            mode: ``"create"`` (default; raises if ``path`` exists) or
                ``"overwrite"`` (delete and recreate).

        Returns:
            A :class:`ZeroGRIndex` for the created directory.
        """
        path = Path(path)
        if path.exists():
            if mode == "overwrite":
                shutil.rmtree(path)
            else:
                raise FileExistsError(
                    f"index already exists at {path}. Pass mode='overwrite' to delete and re-create it."
                )
        path.mkdir(parents=True, exist_ok=True)

        docs = [
            {"id": str(d["id"]), "gist": str(d["gist"])}
            for d in docs
            if "id" in d and "gist" in d
        ]
        if not docs:
            raise ValueError("build() received no documents.")

        # save the indexed DocIDs in the format genir.py reads
        write_jsonl(docs, str(path / cls._GIST_FN))

        # save the artifact metadata
        metadata = {
            "type": cls.ARTIFACT_TYPE,
            "format": cls.ARTIFACT_FORMAT,
            "model_name": model_name,
            "start_id": start_id,
            "end_id": end_id,
            "doc_count": len(docs),
        }
        with open(path / cls._META_FN, "w", encoding="utf-8") as f:
            json.dump(metadata, f)

        return cls(path)

    # -- factory ---------------------------------------------------------------
    def generative_retriever(self, model_name: Optional[str] = None, model: Any = None, **kwargs):
        """Return a :class:`zero_gr_generate.ZeroGRGenerativeRetriever` for this index.

        Builds the model-based generative retriever: the model decodes a DocID
        per topic, constrained by the ``newTree`` trie built from this index's
        gists (the same constrained decoding as ``genir.py::generate``). A new
        transformer (and model) is created on every call; keep a reference to
        reuse it.

        Args:
            model_name: The *retrieval* model checkpoint (Hugging Face name or
                local path). It may differ from the DocID tokenizer, which is
                always taken from this index's metadata (``pt_meta.json``). If
                ``None``, zero-shot retrieval with the tokenizer's checkpoint
                is used.
            model: A pre-loaded model, instead of loading from ``model_name``.
            kwargs: Any further arguments for the transformer's constructor
                (e.g. ``num_samples``, ``num_beams``, ``rerank``, ``device``).

        Returns:
            A :class:`zero_gr_generate.ZeroGRGenerativeRetriever`.
        """
        from zero_gr_generate import ZeroGRGenerativeRetriever

        m = self.meta
        return ZeroGRGenerativeRetriever(
            index=self,
            model_name=model_name,
            tokenizer_name=m.get("model_name"),
            model=model,
            start_id=m.get("start_id"),
            end_id=m.get("end_id"),
            **kwargs,
        )

    # -- corpus access -----------------------------------------------------------
    def get_corpus_iter(self) -> Iterable[Dict[str, str]]:
        """Yield ``{"docno", "gist"}`` for each indexed document."""
        for d in read_jsonl(str(self.gist_path)):
            yield {"docno": d["id"], "gist": d["gist"]}

    def __repr__(self) -> str:
        try:
            return f"ZeroGRIndex(path={str(self.path)!r}, docs={self.doc_count})"
        except Exception:
            return f"ZeroGRIndex(path={str(self.path)!r})"


class ZeroGRIndexer(pt.Indexer):
    """PyTerrier indexer that builds a ZeroGR DocID index from generated DocIDs.

    ``index()`` consumes an iter-dict of documents (each with a ``docno`` and
    the generated DocID/gist for that document) and returns a
    :class:`ZeroGRIndex` built at ``index_path``.

    Parameters
    ----------
    index_path : str or Path
        Directory in which to create the index.
    model_name : str, default ``"gpt2"``
        Tokenizer used to build the tree; must match the one used to create
        the DocIDs.
    start_id : int or list[int], optional
        Token(s) marking the start of a DocID (only used by the tree's prefix fn).
    end_id : int, optional
        Token terminating a DocID (used when building and when resolving).
    content_col : str, default ``"gist"``
        Name of the iter-dict field holding the generated DocID.  Falls back to
        ``"text"`` if the named field is absent.
    mode : str, default ``"create"``
        ``"create"`` (raise if the index path exists) or ``"overwrite"``.
    """

    def __init__(
        self,
        index_path: Union[str, Path],
        model_name: str = "gpt2",
        start_id: Optional[object] = None,
        end_id: Optional[int] = None,
        content_col: str = "gist",
        mode: str = "create",
    ):
        self.index_path = index_path
        self.model_name = model_name
        self.start_id = start_id
        self.end_id = end_id
        self.content_col = content_col
        self.mode = mode

    def _iter_docs(self, iterdict) -> List[dict]:
        """Normalise the input (iter-dict or DataFrame) to a list of {id, gist}."""
        if isinstance(iterdict, pd.DataFrame):
            rows = iterdict.to_dict("records")
        else:
            rows = list(iterdict)

        docs: List[dict] = []
        for i, row in enumerate(rows):
            docno = row.get("docno", row.get("docid"))
            content = row.get(self.content_col, row.get("text"))
            if docno is None:
                raise KeyError(f"Document #{i} is missing 'docno'; got {list(row.keys())}")
            if content is None:
                raise KeyError(
                    f"Document #{i} is missing the generated content "
                    f"(expected '{self.content_col}' or 'text'); got {list(row.keys())}"
                )
            docs.append({"id": str(docno), "gist": str(content)})
        return docs

    def index(self, iterdict: Iterable[dict], **kwargs) -> ZeroGRIndex:
        """Consume the documents and build the index at ``index_path``.

        Each dict in ``iterdict`` must contain a ``docno`` and the generated
        DocID (``content_col``, default ``"gist"``).  Returns the built
        :class:`ZeroGRIndex` artifact.
        """
        docs = self._iter_docs(iterdict)
        if not docs:
            raise ValueError("index() received no documents.")
        return ZeroGRIndex.build(
            self.index_path,
            docs,
            model_name=self.model_name,
            start_id=self.start_id,
            end_id=self.end_id,
            mode=self.mode,
        )

    def index_inputs(self) -> List[List[str]]:
        """Declares the expected input fields (used by pt.inspect / schematics)."""
        return [["docno", self.content_col]]


if __name__ == "__main__":
    import argparse
    import os
    import tempfile

    parser = argparse.ArgumentParser(description="Build and smoke-test the ZeroGR PyTerrier indexing pipeline.")
    parser.add_argument("--gist-src", default="dataset/MAIR-Data/gist_ids/ArguAna/title.jsonl",
                        help="stand-in for the DocID generator's output (id -> gist)")
    parser.add_argument("--index-path", default=None,
                        help="index directory to create (default: a temp dir)")
    parser.add_argument("--model", default="meta-llama/Llama-3.2-1B-Instruct",
                        help="tokenizer that created the DocIDs (index metadata)")
    parser.add_argument("--retrieval-model", default=None,
                        help="if set, also run the model-based generative retriever on --queries")
    parser.add_argument("--queries", default="dataset/MAIR-Queries/ArguAna/queries.jsonl")
    parser.add_argument("--num-queries", type=int, default=2)
    parser.add_argument("--num-samples", type=int, default=8)
    args = parser.parse_args()

    # Llama special tokens, matching genir.py::eval (model_type == "Llama").
    llama_start, llama_end = [128007, 271], 128009
    index_path = args.index_path or os.path.join(tempfile.gettempdir(), "zerogr_index_demo")

    # Simulate the DocID generator's output: an iter-dict of {docno, generated gist}.
    generated = [{"docno": d["id"], "gist": d["gist"]} for d in read_jsonl(args.gist_src)]
    print(f"Simulated DocID generator output: {len(generated)} docs (from {args.gist_src})")

    indexer = ZeroGRIndexer(index_path, args.model, llama_start, llama_end)
    index = indexer.index(generated)          # writes the index directory
    print("index:", index)
    print("contents of", index.index_path, "->", sorted(os.listdir(index.index_path)))
    print("meta:", index.meta)

    # Reload from disk via the artifact load path, and confirm the package files.
    reloaded = ZeroGRIndex.load(index.path)
    print("\nreloaded via ZeroGRIndex.load:", reloaded)
    print("package files:", [rel for rel, _ in index._package_files()])
    print("artifact type/format:",
          pt.inspect.artifact_type_format(type(reloaded)))

    # Optional: run the model-based generative retriever (loads the model).
    if args.retrieval_model:
        queries = read_jsonl(args.queries)[: args.num_queries]
        gen_retriever = reloaded.generative_retriever(
            model_name=args.retrieval_model, num_samples=args.num_samples, verbose=True)
        topics = pd.DataFrame([{"qid": str(q["qid"]), "query": q["query"]} for q in queries])
        print("\n=== generative retrieval (model + newTree) ===")
        print(gen_retriever(topics).head(5 * len(queries)).to_string(index=False))
