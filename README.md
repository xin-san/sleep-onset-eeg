# Sleep-onset prediction from streaming EEG

Every 5 seconds a model reads one window of four-channel EEG from a headband and predicts how many
seconds are left until N2 sleep, up to 600. The task is Track 3 of the
[EEG/EMG Foundation Challenge 2026](https://neural-interfaces26.github.io/) at NeurIPS.

My entry, a large ensemble, is
[10th of 215 on the leaderboard](https://neural-interfaces26.github.io/leaderboard.html) with an error
of 31.93 s (user TANXIN). This repo has a compact version of its main network and the evaluation
harness, not the full ensemble.

## Results

5-fold cross-validation on the 500 public training recordings, half the score from people the model has
seen before and half from new people. The error is the challenge's W-bMAE in seconds, lower is better.
It averages the error over four ranges of time left, and the last 40 s before sleep weigh ten times as
much as the range above 300 s.

| Model | From the start of the recording | From 180 s in |
|---|---|---|
| Always 35 s | 62.30 | 55.32 |
| Small GRU (3 seeds, mean ± SD) | 39.92 ± 0.14 | 37.13 ± 0.09 |

The sealed test leaves out the opening minutes of each recording, hence the second column. Five people
were asleep by then, and their streams start one window before sleep. The sealed recordings
are not public, so these numbers are not comparable with the leaderboard.

## Code

- `models/`: a causal GRU over spectral features. It predicts a distribution over the time left and
  answers with the value that minimises the expected error.
- `harness/`: streams each recording one window at a time through the organisers' own scoring code. A
  score is marked as unverified unless every fold ran and the code on disk matched the commit.
- `tools/plant_bugs.py`: plants 32 bugs one at a time and checks that the tests catch each of them.

## Usage

Needs Python 3.12 or newer.

```bash
pip install -r requirements.txt
git clone https://github.com/neural-interfaces26/2026-competition ../official
git -C ../official checkout 7160f93
curl -L -o ../nm000287.zip https://data.nemar.org/nm000287/v1.0.0.zip   # 1.1 GB
unzip -q ../nm000287.zip -d ../nm000287

export OFFICIAL_REPO=$PWD/../official
export DATASET_DIR=$PWD/../nm000287
export OUTPUT_DIR=$PWD/../outputs

python -m pytest   # without the dataset, the 10 tests that read it are skipped
python experiments/constant.py
for seed in 0 1 2; do python experiments/gru_small.py $seed; done   # under an hour each on a laptop CPU
```

The data is Muse Sleep-Onset EEG v1.0.0 by the Muse Team
([NEMAR nm000287](https://doi.org/10.82901/nemar.nm000287), CC BY-NC-SA 4.0). The code is MIT licensed.
