# EPFL CS-433 Project 2, Option A: Compute-Limited LLM Training for Math & Code

This is the repository for our team's Project 2, Option A, for EPFL CS-433, winter 2026. The goal of this project is to determine the most efficient attribution of limited computing ressources, for the training of a Large Language Model. More specifically, we try to optimize it for math and coding tasks.

## What to run

Our model was too big to fit in a standard Git push. We had to use LFS in order to push it. Please run `git lfs pull` at root to get our model.

As a grader, you will then have to run
`python -m scripts.evaluate --submission submission/` on your evaluation suite. To check flops, use `python -m scripts.check_flops`.

## Code explanation
We were given a starting structure on which we added our own scripts, and data configurations. We assume you are already familiar with the initial code.

### `submission` folder
`experiment.sh`: this is the experiment runner, that builds our entire project from scratch.

`data_card.json`: a record of the data we used to train our model. 

`data_manifest.json`: a record of the datasets we prepared, with information such as name, number of documents, online input files.

**Tokenizer**: this is the fixed tokenizer that was given in the handout.

`model_000150.pt`: not the model, but a pointer to the model stored via LFS. Please pull with LFS.

### `tasks`, `solvers`, `nanochat`, `data` folders
We did not change those folders.

### `scripts` folder
We added a script `score_codeparrot.py` that we used during the exploration. This script is now unused but we leave it for you to check our work.

### `runs` folder

This is where we put our scripts. The scripts follow a naming convention: the name starts with the author's initial, followed by the experiment number. We left them as a trace of our experiments.
There are both .sh and .slurm files. the .slurm files must be launched inside of EPFL' SCITAS computing clusters (with e.g `sbatch script_name.slurm`). **Among those scripts is the experiment runner, experiment.sh**.
Please execute the scripts from root.

### `configs/data` and `configs/mixture`  folders
We put our own data preparation and data mixture files (.json) in here. Those files are called from our scripts in `runs`.

### `results` folder
This is where we put the results of our experiments. The naming convention is the same as for the runs.

### `k_filter.py` and `my_filters.py`
During our exploratory work, we tried multiple filters on our datasets. We did not use them to create the datasets of the final run, but we left them for your conveniance. k_filter was written by Killian, and my_filters by Ferdinand.

### `uv.lock`
To make our filters, we added hash libraries to the `uv.lock`. Again, we did not need them at the end, but should you be interested in using them, please run `uv sync` first.

## Authors
Killian Didierjean, Simon Streuli, Ferdinand Chiu

### Mentor
Liangze Jiang
