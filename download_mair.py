import os
import json
from datasets import load_dataset
import mair_config

def save_jsonl(dataset, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        for ex in dataset:
            json.dump(ex, f)
            f.write('\n')

def main():
    base = 'dataset'
    for task in mair_config.get_all_tasks():
        # MAIR-Docs
        print(f'Downloading docs for task {task}...')
        docs_ds = load_dataset('MAIR-Bench/MAIR-Docs', task)
        doc_dir = os.path.join(base, 'MAIR-Docs', task)
        os.makedirs(doc_dir, exist_ok=True)
        # Write each split of docs; if only one split, name it docs.jsonl
        if len(docs_ds) == 1:
            split_name = list(docs_ds.keys())[0]
            save_jsonl(docs_ds[split_name], os.path.join(doc_dir, 'docs.jsonl'))
        else:
            for split_name, ds in docs_ds.items():
                filename = f"{split_name}.jsonl"
                save_jsonl(ds, os.path.join(doc_dir, filename))
        # MAIR-Queries
        print(f'Downloading queries for task {task}...')
        queries_ds = load_dataset('MAIR-Bench/MAIR-Queries', task)
        q_dir = os.path.join(base, 'MAIR-Queries', task)
        os.makedirs(q_dir, exist_ok=True)
        if len(queries_ds) == 1:
            split_name = list(queries_ds.keys())[0]
            save_jsonl(queries_ds[split_name], os.path.join(q_dir, 'queries.jsonl'))
        else:
            for split_name, ds in queries_ds.items():
                filename = f"{split_name}.jsonl"
                save_jsonl(ds, os.path.join(q_dir, filename))

if __name__ == '__main__':
    main()
