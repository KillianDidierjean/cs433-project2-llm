# EPFL CS-433 Project 2, Option A: Compute-Limited LLM Training for Math & Code

This is the repository for our team's Project 2, Option A, for EPFL CS-433, winter 2026. The goal of this project is to determine the most efficient attribution of limited computing ressources, for the training of a Large Language Model. More specifically, we try to optimize it for math and coding tasks.

## Code explanation
We were given a starting structure on which we added our own scripts, and data configurations. We assume you are already familiar with the initial code.

### `tasks`, `solvers`, `nanochat`, `data` folders
We did not change those folders.
### `scripts` folder
We added a script `score_codeparrot.py` that we used during the exploration. This script is now unused but we leave it for you to check our work.
### `runs` folder
This is where we put our scripts. The scripts follow a naming convention: the name starts with the author's initial, followed by the experiment number. 
Please execute the scripts fromm root.

### `configs/data` and `configs/mixture`  folders
We put our own data preparation and data mixture files in here. Those files are called from our scripts in `runs`

### `k_filter.py` and `my_filters.py`
During our exploratory work, we tried multiple filters on our datasets. We did not use them to create the datasets of the final run, but we left them for your conveniance. k_filter was written by Killian, and my_filters by Ferdinand.
### `uv.lock`
To make our filters, we added hash libraries to the `uv.lock`. Again, we did not need them at the end, but should you be interested in using them, please run `uv sync` first.

## Authors
Killian Didierjean, Simon Streuli, Ferdinand Chiu

### Mentor
Liangze Jiang
