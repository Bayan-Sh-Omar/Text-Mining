"""Run the project notebooks from the command line (alternative to Colab "Run all").

Notebooks 01-05 are run once per dataset: the DATASET line of the configuration
cell is replaced before execution. 00, 06 and 07 run once.
Executed copies (with outputs) are written to ./executed/.

Examples
    python run_notebooks.py                       # full pipeline: 00, 01-05 x 3 datasets, 06, 07
    python run_notebooks.py --notebooks 01 --datasets bbc
    python run_notebooks.py --dry-run             # only print the plan
"""
import argparse
import os
import re
import sys

NOTEBOOKS = {
    "00": "00_EDA_Preprocessing.ipynb",
    "01": "01_Classical_ML.ipynb",
    "02": "02_Deep_Learning_BiLSTM_CNN.ipynb",
    "03": "03_Transformer_DeBERTa_v3.ipynb",
    "04": "04_ModernBERT.ipynb",
    "05": "05_Embeddings_SetFit_LLM.ipynb",
    "06": "06_Comparison.ipynb",
    "07": "07_CrossDataset_Hybrid_Length.ipynb",
}
PER_DATASET = {"01", "02", "03", "04", "05"}
DATASETS = ["ag_news", "bbc", "20ng"]
DATASET_LINE = re.compile(r'^DATASET\s*=\s*"[^"]*"', flags=re.M)


def plan(notebooks, datasets):
    for key in notebooks:
        if key in PER_DATASET:
            for ds in datasets:
                yield key, ds
        else:
            yield key, None


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--notebooks", nargs="+", default=sorted(NOTEBOOKS), choices=sorted(NOTEBOOKS))
    ap.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    ap.add_argument("--out", default=os.path.join(here, "executed"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    steps = list(plan(sorted(args.notebooks), args.datasets))
    for i, (key, ds) in enumerate(steps, 1):
        print(f"[{i}/{len(steps)}] {NOTEBOOKS[key]}" + (f"  (DATASET = {ds})" if ds else ""))
    if args.dry_run:
        return

    import nbformat
    from nbconvert.preprocessors import ExecutePreprocessor

    os.makedirs(args.out, exist_ok=True)
    for key, ds in steps:
        nb = nbformat.read(os.path.join(here, NOTEBOOKS[key]), as_version=4)
        if ds:
            cfg = next(c for c in nb.cells if c.cell_type == "code" and DATASET_LINE.search(c.source))
            cfg.source = DATASET_LINE.sub(f'DATASET = "{ds}"', cfg.source, count=1)
        name = NOTEBOOKS[key].replace(".ipynb", f"_{ds}.ipynb" if ds else ".ipynb")
        print(f"\n=== running {name} ===", flush=True)
        ExecutePreprocessor(timeout=None, kernel_name="python3").preprocess(nb, {"metadata": {"path": here}})
        nbformat.write(nb, os.path.join(args.out, name))
        print(f"saved -> {os.path.join(args.out, name)}")


if __name__ == "__main__":
    sys.exit(main())
