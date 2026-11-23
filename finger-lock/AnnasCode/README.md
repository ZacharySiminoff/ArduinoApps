# Vfit: a tiny network fitting a V-shaped curve

`Vfit.py` trains a 1-hidden-layer PyTorch network (10 ReLU units) on
`annacode-v.tsv` and shows two plots: the data with the network's fit, and
the loss over training.

## Run it

From the `finger-lock` folder:

    cd AnnasCode
    source .venv/bin/activate      # start the environment (your prompt shows "(.venv)")
    python Vfit.py

A plot window opens (close it to finish). Type `deactivate` to leave the
environment. Or skip activating and run `.venv/bin/python Vfit.py` directly.

## Set up the environment (first time, or on another computer)

    cd AnnasCode
    python3 -m venv .venv
    .venv/bin/pip install -r requirements.txt

On Windows, start it with `.venv\Scripts\activate` instead.

If you rename or move this folder, delete `.venv` and run the two setup
commands again: an environment remembers the folder it was made in.
