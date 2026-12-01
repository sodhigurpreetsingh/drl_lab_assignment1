# DRL Lab Assignment 1 – Team 40

Deep Reinforcement Learning, Lab Assignment 1 (Prayogshala). Group number **G = 40**.

| Team member | Role |
|---|---|
| Gurpreet Singh Sodhi | Team lead |
| Damjot Singh | Member |
| Prabhjot Singh | Member |
| Akhil Sharma | Member |
| Hardeep Singh Dhloria | Member |

## Contents

```
Part1_MAB/   Multi-armed bandit – adaptive credit card fraud investigation
  Team40_MAB.ipynb      executed notebook
  Team40_MAB.py         same notebook as a jupytext (percent) script
  Team 40 – MAB.pdf     exported report
  figures/, *.csv       plots and summary tables written by the notebook
  screenshots/          Prayogshala execution screenshots (shown in the notebook appendix)

Part2_DP/    Dynamic programming – inventory management with VI and PI
  Team40_DP.ipynb, Team40_DP.py, Team 40 – DP.pdf, figures/, dp_comparison.csv, screenshots/
```

## Data

The datasets are provided through the course and are not included in this repository (the fraud data contains
personal details and is ~90 MB). Put them in `data/`:

```
data/fraudDataset.csv
data/InventoryDataset.csv
```

The notebooks also look for the file in the notebook's own folder, so on Prayogshala you can upload it next to the
notebook instead.

## Running

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd Part1_MAB && jupyter nbconvert --to notebook --execute --inplace Team40_MAB.ipynb
cd ../Part2_DP && jupyter nbconvert --to notebook --execute --inplace Team40_DP.ipynb
```

The MAB notebook takes about a minute (7 strategies × 5 runs × 50,000 rounds); the DP notebook takes a few seconds.
All randomness is seeded with G = 40, so the numbers are reproducible.

`export_pdfs.sh` rebuilds the two PDFs from the executed notebooks (nbconvert HTML, printed with headless Chrome).

## Prayogshala submission checklist

1. Run both notebooks on the Prayogshala VM.
2. The first code cell prints the execution timestamp and VM ID. If the ID it finds does not match the dashboard,
   set `VM_ID_FROM_DASHBOARD` in that cell.
3. Take timestamped screenshots of the run, save them in each part's `screenshots/` folder, and re-run the last cell
   so they appear in the appendix.
4. Export the PDFs again and submit `Team 40 – MAB.pdf` and `Team 40 – DP.pdf`.
