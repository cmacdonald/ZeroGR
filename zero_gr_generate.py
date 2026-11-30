"""ZeroGR PyTerrier generative retriever (model + ``newTree``).

This module implements the *retrieval* side of ZeroGR as a PyTerrier
transformer that runs the actual ZeroGR inference, mirroring
``genir.py::eval`` / ``genir.py::generate``:

* the corpus is represented by its DocIDs (gists), indexed in the ``newTree``
  token trie (defined in ``genir.py``), compacted so each document sits at its
  shortest unique DocID prefix terminated by ``end_id``;
* for each topic, ``<instruction>\\n<query>`` is encoded with the model's chat
  template and the model decodes a DocID with ``prefix_allowed_tokens_fn`` set
  to the trie, so that every generated token is a valid indexed DocID prefix
  (constrained decoding; constrained **beam search** when ``num_beams > 1``);
* with ``num_beams == 1``, ``num_samples`` DocIDs are decoded per topic (the
  first greedy, the rest sampled with an annealing temperature, each removed
  from a copy of the trie so DocIDs are drawn without replacement -- exactly
  ``genir.py::generate`` with ``decode_steps``);
* each decoded DocID is resolved back to the corpus docno(s) stored at the
  corresponding trie node, in first-seen order (score ``1/(rank+1)``);
* optionally (``rerank=True``) the candidates are re-scored with the model's
  EOS-token logit on the ``(query, gist)`` chat pair -- the "rank" score of
  ``genir.py::eval``.

Note that this is a genuine *retriever*: it accepts free-text queries and maps
them to DocIDs with the model, rather than resolving an already-indexed DocID
back to its docno.
"""

import copy
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd
import pyterrier as pt

from file_io import read_jsonl

# Per model family, the special tokens used by genir.py (see genir.py::eval / ::train).
_FAMILY_START_ID = {
    "Qwen": [77091, 198],
    "Llama": [128007, 271],
    "t5": [0],
    "Phi": [200019],
}
_FAMILY_PAD_ID = {"Qwen": 151643, "Llama": 128004, "t5": 0, "Phi": 199999}
_FAMILY_EOS_ID = {"Qwen": 151645, "Llama": 128009, "t5": 1, "Phi": 200020}
_FAMILY_RERANK_TOKEN = {"Qwen": 151643, "Llama": 128002, "t5": 0, "Phi": 199999}

DEFAULT_INSTRUCTION = "Retrieve document relevant to the given query."


def _detect_family(model_name: str) -> str:
    """Model family from the checkpoint name, mirroring genir.py::train."""
    if "Qwen" in model_name:
        return "Qwen"
    if "t5" in model_name.lower():
        return "t5"
    if "Phi" in model_name:
        return "Phi"
    return "Llama"


class ZeroGRGenerativeRetriever(pt.Transformer):
    """A :class:`~pyterrier.Transformer` that performs ZeroGR generative
    retrieval: for each topic a causal language model decodes DocIDs (gists)
    **constrained by the ``newTree`` DocID trie** (defined in ``genir.py``), so
    that every generated token is a valid indexed DocID prefix -- the same
    constrained decoding as ``genir.py::generate`` -- and the decoded DocIDs
    are resolved back to corpus docnos.

    Parameters
    ----------
    index : ZeroGRIndex | str | Path | list[dict]
        The DocID index. Either a :class:`zero_gr_index.ZeroGRIndex`, a path to
        a ZeroGR index directory (containing ``gist_ids.jsonl`` and, optionally,
        ``pt_meta.json``), or an iterable of ``{"id", "gist"}`` dicts (the
        ``read_jsonl()`` format).
    model_name : str, optional
        The *retrieval* model checkpoint (Hugging Face name or local path). It
        may differ from the DocID tokenizer; if ``None`` it defaults to the
        tokenizer's checkpoint (zero-shot retrieval with the DocID generator
        itself). Ignored when ``model`` is given.
    tokenizer_name : str, optional
        The tokenizer used to build the tree and decode DocIDs; must match the
        one used to create the DocIDs. If ``None`` it is taken from the index
        metadata (``pt_meta.json``), else from ``model_name``.
    model : optional
        A pre-loaded ``AutoModelForCausalLM`` (e.g. to share weights). Must
        already be on ``device``. If given, ``model_name`` is not used.
    tokenizer : optional
        A pre-loaded ``AutoTokenizer``. If given, ``tokenizer_name`` is not
        used.
    device : str, optional
        Inference device. If ``None``, ``"cuda"`` if available else ``"cpu"``.
    dtype : torch.dtype, optional
        Model dtype when loading. If ``None``, ``bfloat16`` on CUDA (as in
        ``genir.py``) else ``float32``.
    start_id : int or list[int], optional
        Token(s) marking the start of a generated DocID; the tree's prefix
        function skips tokens up to its last occurrence. Defaults to the index
        metadata, else the per-family values of ``genir.py::eval``.
    end_id : int, optional
        Token terminating a DocID. Defaults to the index metadata, else the
        per-family value of ``genir.py::eval``.
    instruction : str, optional
        The task instruction prepended to each query (``genir.py::eval`` uses
        the query dataset's ``instruction`` field). Default:
        ``"Retrieve document relevant to the given query."``
    max_query_tokens : int, default 128
        The query is truncated to this many tokens before prompting (as in
        ``genir.py::eval``).
    max_new_tokens : int, default 64
        Maximum DocID length to decode (as in ``genir.py::generate``).
    num_samples : int, default 100
        Best-of-N decodes per topic when ``num_beams == 1`` (first greedy,
        then sampled with an annealing temperature, each removed from a copy of
        the trie -- ``genir.py::generate`` / ``decode_steps=100``). Ignored
        when ``num_beams > 1``.
    num_beams : int, default 1
        If greater than 1, runs **constrained beam search** instead
        (``do_sample=False, num_beams=num_beams, num_return_sequences=num_beams``).
    rerank : bool, default False
        If True, re-scores the decoded candidates with the model's EOS-token
        logit on the ``(query, gist)`` chat pair (the "rank" score of
        ``genir.py::eval``).
    rerank_batch_size : int, default 16
        Chunk size for the reranking forward passes.
    rerank_token : int, optional
        The token whose logit is used as the rerank score. Defaults to the
        per-family value of ``genir.py::eval`` (the EOS token for Llama).
    max_hits : int, default 100
        Cap on the number of docnos returned per topic.
    verbose : bool, default False
        Show a progress bar over topics.
    model_kwargs : dict
        Passed through to ``AutoModelForCausalLM.from_pretrained``.

    Output
    ------
    A PyTerrier result frame with columns ``qid, docno, score, rank``. Without
    ``rerank``, ``score`` is the ordinal ``1/(rank+1)`` (generation order, as
    in ``genir.py::eval``); with ``rerank`` it is the EOS logit.

    Example
    -------
    ::

        import pyterrier as pt
        from zero_gr_generate import ZeroGRGenerativeRetriever

        retriever = ZeroGRGenerativeRetriever(
            index="index/zerogr_vaswani",
            model_name="meta-llama/Llama-3.2-1B-Instruct",
            num_samples=32,          # or num_beams=8 for constrained beam search
        )
        topics = pt.new.queries(["a query", "another query"])
        results = retriever(topics)
    """

    def __init__(
        self,
        index: Union[Any, str, os.PathLike, List[dict]],
        model_name: Optional[str] = None,
        tokenizer_name: Optional[str] = None,
        model: Optional[Any] = None,
        tokenizer: Optional[Any] = None,
        device: Optional[str] = None,
        dtype: Optional[Any] = None,
        start_id: Optional[Union[int, List[int]]] = None,
        end_id: Optional[int] = None,
        instruction: Optional[str] = None,
        max_query_tokens: int = 128,
        max_new_tokens: int = 64,
        num_samples: int = 100,
        num_beams: int = 1,
        rerank: bool = False,
        rerank_batch_size: int = 16,
        rerank_token: Optional[int] = None,
        max_hits: int = 100,
        verbose: bool = False,
        **model_kwargs,
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        # -- resolve the index (docs + optional metadata) ------------------------
        meta: Optional[Dict[str, Any]] = None
        if isinstance(index, (str, os.PathLike)):
            path = Path(index)
            docs = read_jsonl(str(path / "gist_ids.jsonl"))
            meta_file = path / "pt_meta.json"
            if meta_file.exists():
                with open(meta_file, encoding="utf-8") as f:
                    meta = json.load(f)
        elif hasattr(index, "gist_path") and hasattr(index, "meta"):
            # a zero_gr_index.ZeroGRIndex
            docs = read_jsonl(str(index.gist_path))
            meta = index.meta
        else:
            docs = list(index)
        docs = [{"id": str(d["id"]), "gist": str(d["gist"])} for d in docs]
        if not docs:
            raise ValueError(
                "ZeroGRGenerativeRetriever received no documents; `index` must be a "
                "ZeroGRIndex, a path to a ZeroGR index directory, or a non-empty "
                "iterable of {'id', 'gist'} dicts."
            )
        meta = meta or {}

        # -- resolve tokenizer / model names --------------------------------------
        if tokenizer_name is None:
            tokenizer_name = meta.get("model_name")
        if model_name is None:
            model_name = tokenizer_name  # zero-shot: decode with the DocID tokenizer's checkpoint
        if model is None and model_name is None:
            raise ValueError("Provide either `model` or `model_name`.")
        if tokenizer is None and tokenizer_name is None:
            raise ValueError("Provide either `tokenizer` or `tokenizer_name`.")

        self.family = _detect_family(tokenizer_name or "")
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        if tokenizer is None:
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        else:
            self.tokenizer = tokenizer
        if model is None:
            import genir

            if dtype is None:
                dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=dtype,
                attn_implementation=genir.get_attn_impl(),
                **model_kwargs,
            )
            self.model.to(self.device)
        else:
            self.model = model
        self.model.eval()

        # -- special tokens (as in genir.py) ---------------------------------------
        if self.tokenizer.pad_token_id is None:
            self.pad_id = (
                _FAMILY_PAD_ID[self.family]
                if _FAMILY_PAD_ID[self.family] < len(self.tokenizer)
                else self.tokenizer.eos_token_id
            )
        else:
            self.pad_id = self.tokenizer.pad_token_id
        self.eos_id = _FAMILY_EOS_ID[self.family]
        if rerank_token is None:
            rerank_token = _FAMILY_RERANK_TOKEN[self.family]
        self.rerank_token = int(rerank_token)
        if start_id is None:
            start_id = meta.get("start_id")
        if start_id is None:
            start_id = _FAMILY_START_ID[self.family]
        if end_id is None:
            end_id = meta.get("end_id")
        if end_id is None:
            end_id = self.eos_id

        # -- build the DocID trie (as in genir.py::eval) -----------------------------
        import genir

        self.tree = genir.newTree(
            start_id=list(start_id), end_id=int(end_id), tokenizer=self.tokenizer
        )
        self._tree_stats = self.tree.build(docs)

        self.docs = {d["id"]: d["gist"] for d in docs}
        self.doc_count = len(docs)
        self.instruction = DEFAULT_INSTRUCTION if instruction is None else instruction
        if max_query_tokens < 1:
            raise ValueError("max_query_tokens must be >= 1")
        self.max_query_tokens = int(max_query_tokens)
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be >= 1")
        self.max_new_tokens = int(max_new_tokens)
        if num_samples < 1:
            raise ValueError("num_samples must be >= 1")
        self.num_samples = int(num_samples)
        if num_beams < 1:
            raise ValueError("num_beams must be >= 1")
        self.num_beams = int(num_beams)
        self.rerank = bool(rerank)
        if rerank_batch_size < 1:
            raise ValueError("rerank_batch_size must be >= 1")
        self.rerank_batch_size = int(rerank_batch_size)
        if max_hits < 1:
            raise ValueError("max_hits must be >= 1")
        self.max_hits = int(max_hits)
        self.verbose = bool(verbose)

    # ---------------------------------------------------------------------------
    def _prepare_prompt(self, query: str) -> Tuple[List[int], str]:
        """Truncate the query, prepend the instruction, and encode the prompt
        (chat template for decoder models; plain encode for T5) -- as in
        ``genir.py::eval``. Returns ``(input_ids, instruction_plus_query)``."""
        import genir

        query = self.tokenizer.decode(
            self.tokenizer.encode(query, add_special_tokens=False)[: self.max_query_tokens],
            skip_special_tokens=True,
        )
        inst = f"{self.instruction}\n{query}"
        if self.family == "t5":
            input_ids = list(self.tokenizer.encode(inst))
        else:
            input_ids = genir._to_id_list(
                self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": inst}],
                    tokenize=True,
                    add_generation_prompt=True,
                )
            )
        return input_ids, inst

    def _decode(self, input_ids: List[int]) -> List[List[int]]:
        """Decode candidate DocID token sequences for one prompt, constrained
        by the trie -- as in ``genir.py::generate``."""
        import genir
        import torch

        input_ids = torch.tensor([input_ids], device=self.device)
        prompt_len = int(input_ids.shape[-1])
        common = dict(
            max_new_tokens=self.max_new_tokens,
            pad_token_id=self.pad_id,
            eos_token_id=self.eos_id,
        )
        if self.num_beams > 1:
            # constrained beam search: the top beams, best first
            with torch.no_grad():
                gen = self.model.generate(
                    input_ids=input_ids,
                    do_sample=False,
                    num_beams=self.num_beams,
                    num_return_sequences=self.num_beams,
                    prefix_allowed_tokens_fn=self.tree,
                    **common,
                )
            return [row[prompt_len:] for row in gen.cpu().tolist()]

        # best-of-N sampling without replacement (genir.py::generate, decode_steps)
        steps = min(self.num_samples, self.doc_count)
        temp_tree = copy.deepcopy(self.tree)
        seqs = []
        for t in range(steps):
            if t == 0:
                gen_kwargs = dict(do_sample=False)
            else:
                temperature = max(genir.normalized_sigmoid(t / steps, k=10, m=0.1) * 1.5, 1e-4)
                gen_kwargs = dict(do_sample=True, temperature=temperature)
            with torch.no_grad():
                gen = self.model.generate(
                    input_ids=input_ids,
                    prefix_allowed_tokens_fn=temp_tree,
                    **common,
                    **gen_kwargs,
                )
            toks = gen.cpu().tolist()[0][prompt_len:]
            temp_tree.remove(toks)
            seqs.append(toks)
        return seqs

    def _resolve(self, seqs: List[List[int]]) -> List[str]:
        """Resolve DocID token sequences to docnos, in first-seen order."""
        doc_ids: List[str] = []
        seen = set()
        for toks in seqs:
            for doc_id in self.tree.get(toks) or []:
                doc_id = str(doc_id)
                if doc_id not in seen:
                    seen.add(doc_id)
                    doc_ids.append(doc_id)
                if len(doc_ids) >= self.max_hits:
                    return doc_ids
        return doc_ids

    def _retrieve(self, query: str) -> Tuple[List[str], str]:
        input_ids, inst = self._prepare_prompt(query)
        seqs = self._decode(input_ids)
        return self._resolve(seqs), inst

    def _rerank(self, inst: str, doc_ids: List[str]) -> List[float]:
        """Re-score candidates with the model's EOS-token logit on the
        ``(query, gist)`` chat pair -- the "rank" score of ``genir.py::eval``."""
        import genir
        import torch
        from torch.nn.utils.rnn import pad_sequence

        groups = []
        for doc_id in doc_ids:
            ids, _ = genir.llama_encode(inst, self.docs[doc_id], self.tokenizer)
            groups.append(torch.tensor(ids[:200]))
        scores: List[float] = []
        for start in range(0, len(groups), self.rerank_batch_size):
            batch = pad_sequence(
                groups[start : start + self.rerank_batch_size],
                batch_first=True,
                padding_value=self.pad_id,
            )
            attention_mask = batch.ne(self.pad_id)
            token_indices = torch.arange(attention_mask.shape[-1], dtype=torch.long)
            last_non_pad_token = (token_indices * attention_mask.long()).argmax(-1)
            with torch.no_grad():
                logits = self.model(
                    input_ids=batch.to(self.device),
                    attention_mask=attention_mask.to(self.device),
                ).logits
            sub_scores = logits[
                torch.arange(len(batch), device=logits.device),
                last_non_pad_token.to(logits.device),
                self.rerank_token,
            ]
            scores.extend(sub_scores.float().cpu().tolist())
        return scores

    # ---------------------------------------------------------------------------
    def retrieve(self, query: str) -> List[str]:
        """Resolve a free-text query to a ranked list of docnos."""
        doc_ids, _ = self._retrieve(query)
        return doc_ids

    def transform(self, topics: pd.DataFrame) -> pd.DataFrame:
        """Transform a frame of topics into a ZeroGR generative-retrieval ranking.

        ``topics`` must contain at least ``qid`` and ``query``. Returns a frame
        with columns ``qid, docno, score, rank``.
        """
        if not isinstance(topics, pd.DataFrame):
            raise TypeError("topics must be a pandas DataFrame")
        missing = {"qid", "query"} - set(topics.columns)
        if missing:
            raise ValueError(f"topics must contain columns {sorted(missing)}")

        rows: List[dict] = []
        items = list(topics[["qid", "query"]].itertuples(index=False, name=None))
        if self.verbose:
            items = pt.tqdm(items, total=len(items), unit="q", desc="zerogr-generate")
        for qid, query in items:
            doc_ids, inst = self._retrieve(str(query))
            if self.rerank and doc_ids:
                scores = self._rerank(inst, doc_ids)
            else:
                scores = [1.0 / (rank + 1) for rank in range(len(doc_ids))]
            for rank, doc_id in enumerate(doc_ids):
                rows.append(
                    {"qid": qid, "docno": doc_id, "score": float(scores[rank]), "rank": rank}
                )

        out = pd.DataFrame(rows, columns=["qid", "docno", "score", "rank"])
        if len(out) > 0:
            out = (
                out.sort_values(["qid", "score"], ascending=[True, False], kind="mergesort")
                .reset_index(drop=True)
            )
        return out


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Smoke-test the ZeroGR generative retriever (model + newTree).")
    parser.add_argument("--gist", default="dataset/MAIR-Data/gist_ids/ArguAna/title.jsonl",
                        help="DocID file (id -> gist) used to build the tree")
    parser.add_argument("--queries", default="dataset/MAIR-Queries/ArguAna/queries.jsonl")
    parser.add_argument("--model", default="meta-llama/Llama-3.2-1B-Instruct",
                        help="retrieval checkpoint")
    parser.add_argument("--tokenizer", default=None,
                        help="tokenizer that created the DocIDs (default: --model)")
    parser.add_argument("--num-queries", type=int, default=3)
    parser.add_argument("--num-samples", type=int, default=16)
    parser.add_argument("--num-beams", type=int, default=1,
                        help="if > 1, run constrained beam search instead of best-of-N sampling")
    parser.add_argument("--rerank", action="store_true", help="re-score with the EOS-logit rerank")
    parser.add_argument("--top", type=int, default=5)
    args = parser.parse_args()

    doc_ids = read_jsonl(args.gist)
    print(f"Loaded {len(doc_ids)} DocIDs from {args.gist}")

    retriever = ZeroGRGenerativeRetriever(
        index=doc_ids,
        model_name=args.model,
        tokenizer_name=args.tokenizer or args.model,
        num_samples=args.num_samples,
        num_beams=args.num_beams,
        rerank=args.rerank,
        verbose=True,
    )
    print(f"tree stats: {retriever._tree_stats}")

    queries = read_jsonl(args.queries)[: args.num_queries]
    for item in queries:
        hits = retriever.retrieve(item["query"])
        relevant = {str(x["id"]) for x in item["labels"]}
        print(f"\n[qid={item['qid']}] query: {item['query'][:80]!r}")
        print(f"  top {min(args.top, len(hits))}: {hits[: args.top]}")
        print(f"  relevant in top-10: {len(relevant & set(hits[:10]))}, in all: {len(relevant & set(hits))}")
