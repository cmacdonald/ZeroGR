import os
import sys
import math
from warnings import warn
import pandas as pd
import pyterrier as pt
import pyterrier_alpha as pta
from more_itertools import chunked


def _spawn_can_reimport_main():
    """Whether a spawned subprocess can re-import the current main module.

    The 'spawn' multiprocessing start method re-imports the main module of the current process in the
    spawned subprocess (this is what makes objects defined in the main module picklable). It does this
    by name if the main module has a spec (e.g. Jupyter notebook kernels), or by path if the main module
    has a ``__file__`` (e.g. scripts). It fails when the process was started from standard input (e.g.
    piped code), where ``__file__`` is '<stdin>' and does not refer to a real file.
    """
    main = sys.modules.get('__main__')
    if main is None:
        return False
    if getattr(main.__spec__, 'name', None) is not None:
        return True
    main_path = getattr(main, '__file__', None)
    if main_path is None:
        return True # e.g. interactive interpreter or `python -c`: spawn leaves the main module alone
    return os.path.isfile(main_path)


def _ensure_vllm_spawn_if_needed():
    """Make sure vLLM's engine core can be launched, given the state of CUDA in the current process.

    vLLM launches its engine core in a subprocess, using the start method given by the
    VLLM_WORKER_MULTIPROC_METHOD environment variable (default: 'fork'). If CUDA has already been
    initialised in this process (or in an ancestor process), a forked subprocess cannot (re)initialise
    CUDA, and the engine core fails with 'Cannot re-initialize CUDA in forked subprocess'. vLLM detects
    the former case, but not the latter, so we handle both here by using the 'spawn' start method, or by
    running the engine core in the current process if 'spawn' is not possible.
    """
    if os.environ.get('VLLM_WORKER_MULTIPROC_METHOD'):
        return # the start method has been explicitly chosen
    try:
        import torch
    except ImportError:
        return
    # NB: deliberately no torch.cuda.is_available() check here -- that call initialises the CUDA
    # driver in the current process, which would itself taint any forked subprocess (while
    # torch.cuda.is_initialized() would still report False, defeating the check below).
    is_in_bad_fork = getattr(torch.cuda, '_is_in_bad_fork', None)
    cuda_tainted = torch.cuda.is_initialized() or (is_in_bad_fork() if callable(is_in_bad_fork) else False)
    if not cuda_tainted:
        return
    if _spawn_can_reimport_main():
        os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'
        return
    warn("CUDA has already been initialised in this process (or an ancestor process), so the vLLM engine "
         "core subprocess must be spawned, but the current main module (e.g. code piped to python's "
         "standard input) cannot be re-imported by a spawned subprocess. The vLLM engine core will be "
         "run in the current process instead. Running this code from a script file (with top-level code "
         "guarded by `if __name__ == '__main__':`) or a Jupyter notebook avoids this.", UserWarning)
    os.environ['VLLM_ENABLE_V1_MULTIPROCESSING'] = '0'


class _ZeroGRDocIDBase(pt.Transformer):
    """A :class:`~pyterrier.Transformer` that generates DocIDs (gists) from documents using the DocID
    generator of the ZeroGR framework for zero-shot generative retrieval (Sun et al., 2025).

    This is a base class shared by the vLLM-based and Hugging Face-based implementations; see
    :class:`ZeroGRDocID` and :class:`ZeroGRDocID_HF`.

    By default, these transformers use the
    [`luxinyayaya/ZeroGR-DocID-Generator`](https://huggingface.co/luxinyayaya/ZeroGR-DocID-Generator)
    checkpoint, an instruction-tuned Llama-3.2-1B-Instruct. Each document is presented to the model
    together with the ZeroGR DocID task instructions, and the model generates one (or more) DocID(s)
    per document: short, lowercase, term-based identifiers in the range of 6-8 words.

    The generated DocIDs are stored in the ``out_attr`` column (default ``"gist"``), which is the
    ``content_col`` expected by :class:`zero_gr_index.ZeroGRIndexer`, so the generator composes
    directly with the indexer::

        from zero_gr_docid import ZeroGRDocID
        from zero_gr_index import ZeroGRIndexer

        docid_gen = ZeroGRDocID.HF()
        indexer = ZeroGRIndexer("index/zerogr_arguana",
                                model_name=docid_gen.checkpoint,
                                start_id=docid_gen.start_id, end_id=docid_gen.end_id)
        pipeline = docid_gen >> indexer
        index = pipeline.index(corpus_iter)  # iter-dict of {'docno': ..., 'text': ...}

    .. seealso::

        The inference procedure is adapted from
        `title_vllm.py <https://github.com/luxinyayaya/ZeroGR/blob/main/title_vllm.py>`_
        in the ZeroGR repository.
    """
    # Token IDs delimiting the generated DocIDs, hard-coded for the default checkpoint family
    # (Llama-based; from genir.py::eval): start_id is the last token(s) of the chat-template
    # generation prompt, and end_id is the token that terminates a DocID in the tree. The
    # indexer / retriever that consume the generated DocIDs must be built with these same IDs
    # (e.g. ZeroGRIndexer(..., start_id=gen.start_id, end_id=gen.end_id)). Override these (as
    # instance attributes) when using a checkpoint from a different model family -- see genir.py
    # for the per-family values (e.g. Qwen: [77091, 198] / 151645).
    START_ID = [128007, 271]  # Llama-3.2
    END_ID = 128009           # Llama-3.2 <|eot_id|>

    def __init__(self,
                 checkpoint=None,
                 num_samples=1,
                 doc_attr="text",
                 append=False,
                 out_attr="gist",
                 verbose=False,
                 max_doc_words=128,
                 max_doc_tokens=300,
                 max_tokens=64,
                 temperature=None):
        """
        Args:
            checkpoint: The checkpoint to use for the model. If None, uses the local
                ``models/Llama-3.2-1B-Instruct-ID`` if it exists, otherwise
                'luxinyayaya/ZeroGR-DocID-Generator'.
            num_samples: The number of DocIDs to generate per document.
            doc_attr: The attribute in the input DataFrame that contains the documents.
            append: If True, the generated DocIDs are appended to the documents. Otherwise, the DocIDs are stored in a separate attribute.
            out_attr: The attribute in the output DataFrame to store the generated DocIDs.
            verbose: If True, displays a progress bar.
            max_doc_words: The maximum number of words of each document to use for DocID generation.
            max_doc_tokens: The maximum number of document tokens to use for DocID generation.
            max_tokens: The maximum number of tokens to generate per DocID.
            temperature: The temperature used when sampling the DocIDs. If None, defaults to 0.0 when
                ``num_samples`` is 1 (deterministic) and 1.0 otherwise, matching ``title_vllm.py``.
        """
        if checkpoint is None:
            local = os.path.join('models', 'Llama-3.2-1B-Instruct-ID')
            checkpoint = local if os.path.exists(local) else 'luxinyayaya/ZeroGR-DocID-Generator'
        self.checkpoint = checkpoint
        # token IDs delimiting the generated DocIDs (see the START_ID / END_ID class attributes);
        # expose them so the consuming ZeroGRIndexer / ZeroGRRetriever can be built with the
        # matching IDs: ZeroGRIndexer(..., start_id=gen.start_id, end_id=gen.end_id)
        self.start_id = list(self.START_ID)
        self.end_id = self.END_ID
        self.num_samples = num_samples
        self.doc_attr = doc_attr
        self.append = append
        self.out_attr = out_attr
        if append:
            assert out_attr == 'gist', "append=True cannot be used with out_attr"
        self.verbose = verbose
        self.max_doc_words = max_doc_words
        self.max_doc_tokens = max_doc_tokens
        self.max_tokens = max_tokens
        if temperature is None:
            # match title_vllm.py: deterministic for a single DocID, sampled otherwise
            temperature = 0.0 if num_samples == 1 else 1.0
        self.temperature = temperature
        # import transformers lazily, so that importing this module does not import torch
        from transformers import AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint)

    @classmethod
    def VLLM(cls, *args, **kwargs) -> 'ZeroGRDocID':
        """Returns a :class:`ZeroGRDocID` (vLLM-based) DocID generator."""
        return ZeroGRDocID(*args, **kwargs)

    @classmethod
    def HF(cls, *args, **kwargs) -> 'ZeroGRDocID_HF':
        """Returns a :class:`ZeroGRDocID_HF` (Hugging Face transformers-based) DocID generator."""
        return ZeroGRDocID_HF(*args, **kwargs)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Applies the DocID generation transformation."""
        with pta.validate.any(df) as v:
            v.document_frame(extra_columns=[self.doc_attr])
            v.result_frame(extra_columns=[self.doc_attr])
            v.columns(includes=[self.doc_attr])
        docs = list(df[self.doc_attr])
        if len(df) == 0:
            per_doc = []
        else:
            per_doc = self._generate(docs)
        if self.append:
            output = [f'{doc}\n{gen}' for doc, gen in zip(docs,
                                                           ['\n'.join(g) for g in per_doc])]
            df = df.assign(**{self.doc_attr: output}) # replace doc content
        elif self.num_samples == 1:
            df = df.assign(**{self.out_attr: [g[0] for g in per_doc]}) # add new column
        else:
            # one row per generated DocID (the per-gist {"id", "gist"} shape of title_vllm.py's output)
            rows = [i for i, g in enumerate(per_doc) for _ in g]
            gists = [gist for g in per_doc for gist in g]
            df = df.iloc[rows].reset_index(drop=True).assign(**{self.out_attr: gists})
        return df

    def _generate(self, docs):
        """Generates the DocIDs for the given documents. Returns a list (per document) of lists of the
        generated DocID strings."""
        raise NotImplementedError

    def _build_prompt(self, doc):
        doc_text = " ".join(doc.split()[:self.max_doc_words])
        doc_text = self.tokenizer.decode(self.tokenizer.encode(doc_text, add_special_tokens=False)[:self.max_doc_tokens],
                                          skip_special_tokens=True)
        prompt = f"""1. **Length**: Strictly 6-8 words (terms/words)  
2. **Term Inclusion**: Must include 3-5 core terms directly from the document  
3. **Term Positioning**: Rank by relevance and importance (highest → lowest,
general → specific)
4. **Formatting**:  
   - Use lowercase letters, numbers, and spaces only  
   - Preserve special terms/symbols (e.g., PD3.1)  
   - **No articles** (a, the), **linking verbs**, or auxiliary verbs  
   - **No verbs** (use nouns/adjectives only)  
5. **Requirements**:  
   - Terms must be derivable from the document
   - Ensure uniqueness and precise core content representation  
   
    
 {doc_text}"""
        return self.tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                                  tokenize=False,
                                                  add_generation_prompt=True)


class ZeroGRDocID(_ZeroGRDocIDBase):
    """A :class:`~pyterrier.Transformer` that generates DocIDs (gists) from documents using the DocID
    generator of the ZeroGR framework for zero-shot generative retrieval (Sun et al., 2025), with
    inference performed by [vLLM](https://docs.vllm.ai/). A CUDA-compatible GPU is required.

    This class can be constructed explicitly with :meth:`ZeroGRDocID.VLLM`, and a Hugging Face
    transformers-based variant (which can run on CPU) is available with :meth:`ZeroGRDocID.HF`.

    vLLM runs its engine core in a separate process. If CUDA has already been initialised in the current
    process (e.g. by another model in the same notebook), that process must be started with the 'spawn'
    start method, which ``ZeroGRDocID`` does automatically; in this case, if the code is run from a
    script, the top-level code should be guarded by ``if __name__ == '__main__':``. If the main module
    cannot be re-imported by a spawned process (e.g. code piped to ``python``'s standard input), the
    engine core is run in the current process instead. The start method and engine process can be
    controlled with the ``VLLM_WORKER_MULTIPROC_METHOD`` and ``VLLM_ENABLE_V1_MULTIPROCESSING``
    environment variables.
    """
    def __init__(self,
                 checkpoint=None,
                 num_samples=1,
                 doc_attr="text",
                 append=False,
                 out_attr="gist",
                 verbose=False,
                 max_doc_words=128,
                 max_doc_tokens=300,
                 max_tokens=64,
                 temperature=None,
                 gpu_memory_utilization=0.7,
                 max_model_len=1024,
                 dtype='bfloat16',
                 **llm_kwargs):
        """
        Args:
            checkpoint: The checkpoint to use for the model. If None, uses the local
                ``models/Llama-3.2-1B-Instruct-ID`` if it exists, otherwise
                'luxinyayaya/ZeroGR-DocID-Generator'.
            num_samples: The number of DocIDs to generate per document.
            doc_attr: The attribute in the input DataFrame that contains the documents.
            append: If True, the generated DocIDs are appended to the documents. Otherwise, the DocIDs are stored in a separate attribute.
            out_attr: The attribute in the output DataFrame to store the generated DocIDs.
            verbose: If True, displays a progress bar.
            max_doc_words: The maximum number of words of each document to use for DocID generation.
            max_doc_tokens: The maximum number of document tokens to use for DocID generation.
            max_tokens: The maximum number of tokens to generate per DocID.
            temperature: The temperature used when sampling the DocIDs. If None, defaults to 0.0 when
                ``num_samples`` is 1 (deterministic) and 1.0 otherwise, matching ``title_vllm.py``.
            gpu_memory_utilization: The GPU memory utilization, passed to vLLM's LLM.
            max_model_len: The maximum sequence length (context plus generated DocIDs), passed to vLLM's LLM.
            dtype: The data type, passed to vLLM's LLM.
            llm_kwargs: Any additional keyword arguments passed to vLLM's LLM constructor.
        """
        super().__init__(checkpoint=checkpoint,
                         num_samples=num_samples,
                         doc_attr=doc_attr,
                         append=append,
                         out_attr=out_attr,
                         verbose=verbose,
                         max_doc_words=max_doc_words,
                         max_doc_tokens=max_doc_tokens,
                         max_tokens=max_tokens,
                         temperature=temperature)
        _ensure_vllm_spawn_if_needed()
        try:
            from vllm import LLM
        except ImportError as e:
            raise ImportError("ZeroGRDocID requires vLLM, which is not installed. Install it with `pip install vllm`.") from e
        self.llm = LLM(model=self.checkpoint,
                       dtype=dtype,
                       gpu_memory_utilization=gpu_memory_utilization,
                       max_model_len=max_model_len,
                       **llm_kwargs)

    def _generate(self, docs):
        from vllm import SamplingParams
        prompts = [self._build_prompt(doc) for doc in docs]
        sampling_params = SamplingParams(n=self.num_samples,
                                         temperature=self.temperature,
                                         max_tokens=self.max_tokens)
        outputs = self.llm.generate(prompts, sampling_params, use_tqdm=self.verbose)
        return [[x.text.strip() for x in output.outputs] for output in outputs]


class ZeroGRDocID_HF(_ZeroGRDocIDBase):
    """A :class:`~pyterrier.Transformer` that generates DocIDs (gists) from documents using the DocID
    generator of the ZeroGR framework for zero-shot generative retrieval (Sun et al., 2025), with
    inference performed by [Hugging Face transformers](https://huggingface.co/docs/transformers).

    Unlike :class:`ZeroGRDocID`, this variant does not require vLLM (or a GPU), though inference will
    be considerably slower without a GPU.

    Note that this checkpoint is stored in fp32, whereas ``title_vllm.py`` (and the vLLM-based
    :class:`ZeroGRDocID`) runs inference in bfloat16. To exactly reproduce the reference behaviour
    (e.g. to regenerate the published DocIDs), construct with ``dtype=torch.bfloat16``::

        gen = ZeroGRDocID_HF(dtype=torch.bfloat16)
    """
    def __init__(self,
                 checkpoint=None,
                 num_samples=1,
                 doc_attr="text",
                 append=False,
                 out_attr="gist",
                 verbose=False,
                 max_doc_words=128,
                 max_doc_tokens=300,
                 max_tokens=64,
                 temperature=None,
                 device=None,
                 batch_size=8,
                 **model_kwargs):
        """
        Args:
            checkpoint: The checkpoint to use for the model. If None, uses the local
                ``models/Llama-3.2-1B-Instruct-ID`` if it exists, otherwise
                'luxinyayaya/ZeroGR-DocID-Generator'.
            num_samples: The number of DocIDs to generate per document.
            doc_attr: The attribute in the input DataFrame that contains the documents.
            append: If True, the generated DocIDs are appended to the documents. Otherwise, the DocIDs are stored in a separate attribute.
            out_attr: The attribute in the output DataFrame to store the generated DocIDs.
            verbose: If True, displays a progress bar.
            max_doc_words: The maximum number of words of each document to use for DocID generation.
            max_doc_tokens: The maximum number of document tokens to use for DocID generation.
            max_tokens: The maximum number of tokens to generate per DocID.
            temperature: The temperature used when sampling the DocIDs. If None, defaults to 0.0 when
                ``num_samples`` is 1 (deterministic) and 1.0 otherwise, matching ``title_vllm.py``.
            device: The device to use for inference. If None, defaults to 'cuda' if available, otherwise 'cpu'.
            batch_size: The number of documents to process in a single inference batch.
            model_kwargs: Any additional keyword arguments passed to transformers' AutoModelForCausalLM.from_pretrained.
        """
        super().__init__(checkpoint=checkpoint,
                         num_samples=num_samples,
                         doc_attr=doc_attr,
                         append=append,
                         out_attr=out_attr,
                         verbose=verbose,
                         max_doc_words=max_doc_words,
                         max_doc_tokens=max_doc_tokens,
                         max_tokens=max_tokens,
                         temperature=temperature)
        # import torch/transformers lazily, so that importing this module does not import torch
        import torch
        from transformers import AutoModelForCausalLM
        self.batch_size = batch_size
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        self.model = AutoModelForCausalLM.from_pretrained(self.checkpoint, **model_kwargs)
        self.model.to(self.device)
        self.model.eval()
        if self.tokenizer.pad_token is None:
            # Llama tokenizers do not define a pad token; use the EOS token instead
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = 'left' # so that all sequences end with the last prompt token

    def _generate(self, docs):
        import torch
        prompts = [self._build_prompt(doc) for doc in docs]
        do_sample = self.temperature > 0
        num_return = self.num_samples if do_sample else 1
        per_doc = []
        it = range(0, len(prompts), self.batch_size)
        if self.verbose and len(prompts) > 0:
            it = pt.tqdm(it, total=math.ceil(len(prompts)/self.batch_size), unit='d', desc='zerogr-docid')
        for i in it:
            batch = prompts[i:i+self.batch_size]
            inputs = self.tokenizer(batch, return_tensors='pt', padding=True).to(self.device)
            gen_kwargs = dict(max_new_tokens=self.max_tokens, num_return_sequences=num_return)
            if do_sample:
                # top_p=1.0 matches vLLM's SamplingParams default (the checkpoint's
                # generation_config may ship a different value)
                gen_kwargs.update(do_sample=True, temperature=self.temperature, top_p=1.0)
            else:
                # explicitly greedy: overrides the checkpoint's generation_config, which may
                # ship with do_sample=True (in which case model.generate() would sample instead)
                gen_kwargs.update(do_sample=False)
            with torch.no_grad():
                generated = self.model.generate(**inputs, **gen_kwargs)
            new_tokens = generated[:, inputs['input_ids'].shape[1]:]
            gists = [g.strip() for g in self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)]
            if do_sample:
                # the returned sequences are ordered document-major, num_samples per document
                per_doc.extend(list(chunked(gists, num_return)))
            else:
                # greedy decoding is deterministic: replicate the single DocID per document
                per_doc.extend([[g] * self.num_samples for g in gists])
        return per_doc


if __name__ == "__main__":
    import argparse
    import tempfile

    from file_io import read_jsonl
    from zero_gr_index import ZeroGRIndexer

    parser = argparse.ArgumentParser(description="Generate DocIDs (gists) with ZeroGR and index them end-to-end.")
    parser.add_argument("--docs", default="dataset/MAIR-Docs/ArguAna/docs.jsonl",
                        help="MAIR docs.jsonl (records with 'id' and 'doc' keys)")
    parser.add_argument("--num-docs", type=int, default=4, help="number of documents to process")
    parser.add_argument("--num-samples", type=int, default=1, help="number of DocIDs to generate per document")
    parser.add_argument("--backend", choices=["hf", "vllm"], default="hf", help="inference backend")
    parser.add_argument("--index-path", default=None, help="index directory to create (default: a temp dir)")
    args = parser.parse_args()

    index_path = args.index_path or os.path.join(tempfile.gettempdir(), "zerogr_docid_demo")

    # load a few documents and map to the PyTerrier document frame ('docno', 'text')
    docs = read_jsonl(args.docs)[:args.num_docs]
    corpus = pd.DataFrame({"docno": str(d["id"]), "text": d["doc"]} for d in docs)
    print(f"Documents: {len(corpus)} (from {args.docs})")

    if args.backend == "vllm":
        gen = ZeroGRDocID.VLLM(num_samples=args.num_samples, verbose=True)
    else:
        gen = ZeroGRDocID.HF(num_samples=args.num_samples, verbose=True)
    print(f"checkpoint: {gen.checkpoint} | temperature: {gen.temperature}")

    out = gen(corpus)
    print("\n=== generated DocIDs ===")
    print(out[["docno", "gist"]].to_string(index=False))

    # compose the generator with the indexer (reusing the generator's start/end token IDs)
    # and index the (generated) corpus
    indexer = ZeroGRIndexer(index_path, model_name=gen.checkpoint,
                            start_id=gen.start_id, end_id=gen.end_id, mode="overwrite")
    pipeline = gen >> indexer
    index = pipeline.index(iter(corpus.to_dict("records")))
    print(f"\nindex: {index}")
    print("saved ->", index.gist_path)

    # the index's retriever resolves the generated DocIDs back to their docnos
    retriever = index.retriever()
    topics = pd.DataFrame({"qid": out["docno"].astype(str), "query": out["gist"]})
    print("\n=== resolve generated DocIDs via index.retriever() ===")
    print(retriever(topics).to_string(index=False))
