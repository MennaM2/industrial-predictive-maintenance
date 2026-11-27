# Data

Nothing here is committed. Place files in `data/raw/`:

* **AI4I 2020** -> `ai4i2020.csv` (`python scripts/download_ai4i.py`, or download from
  https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset).
  Note: UCI describes it as a *synthetic* dataset.
* **NASA C-MAPSS** -> `train_FD001.txt`, `test_FD001.txt`, `RUL_FD001.txt` (from the NASA
  Prognostics Data Repository "Turbofan Engine Degradation Simulation" zip; a `CMAPSSData/`
  sub-folder is also accepted).
* **Synthetic stream** is generated on the fly by `src/data/synthetic_generator.py`.
