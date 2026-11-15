# Vfit: a tiny network fitting a V-shaped curve

`Vfit.py` trains a 1-hidden-layer PyTorch network (10 ReLU units) on
`annacode-v.tsv` and shows two plots: the data with the network's fit, and
the loss over training.

## Run it

From the `finger-lock` folder:

    cd "Anna'sCode"
    .venv/bin/python Vfit.py

A plot window opens (close it to finish).

## Set up the environment (first time, or on another computer)

    cd "Anna'sCode"
    python3 -m venv .venv
    .venv/bin/pip install -r requirements.txt

On Windows use `.venv\Scripts\python` instead of `.venv/bin/python`.
