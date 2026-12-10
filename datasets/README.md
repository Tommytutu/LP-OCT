# Benchmark matrices

The directory contains all 11 benchmark matrices. Each NPZ stores the binary feature matrix `X`, integer labels `y`, and feature and class names. The seven UCI datasets below were adapted by binarizing the predictors and encoding the class labels. They are distributed under [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/).

| Matrix | UCI source and attribution |
|---|---|
| avila | C. De Stefano, F. Fontanella, M. Maniaci and A. Scotto di Freca (2018), [Avila](https://doi.org/10.24432/C5K02X). |
| banknote | V. Lohweg (2012), [Banknote Authentication](https://doi.org/10.24432/C55P57). |
| diabetic | J. Clore, K. Cios, J. DeShazo and B. Strack (2014), [Diabetes 130-US Hospitals for Years 1999–2008](https://doi.org/10.24432/C5230J). |
| htru2 | R. Lyon (2015), [HTRU2](https://doi.org/10.24432/C5DK6R). |
| letter | D. Slate (1991), [Letter Recognition](https://doi.org/10.24432/C5ZP40). |
| skin | R. Bhatt and A. Dhall (2009), [Skin Segmentation](https://doi.org/10.24432/C5T30C). |
| spambase | M. Hopkins, E. Reeber, G. Forman and J. Suermondt (1999), [Spambase](https://doi.org/10.24432/C53G6X). |

The directory also includes `compas`, `fico`, `give`, and `transactions`. The original providers' attribution and usage terms apply. Named benchmark runs check the file against [catalog.json](catalog.json). For a different encoding or train/test split, pass the file with `--input`.

### Rebuild a matrix from the original tables

The encoder constructs cumulative threshold indicators at empirical deciles for numerical features and equality indicators for categorical features. It drops constant, duplicate and complementary binary columns. The diabetes inputs use grouped diagnosis codes. The FICO encoder handles its documented special values separately from numerical measurements.

Install pandas in the Python environment (`python -m pip install pandas`). For COMPAS, diabetes, FICO, Give Me Some Credit and transactions, put the original tables in one directory as `compas.csv`, `diabetic.csv`, `fico.csv`, `give.csv` or `transactions.csv`. For the other six datasets, extract the UCI data under `raw_uci/<dataset>/` in that directory; the Avila archive retains its inner `avila/` folder.

```powershell
.\.venv\Scripts\python scripts/prepare_data.py --dataset fico --source-dir raw-data --output-dir processed
.\.venv\Scripts\python run.py --method PB-CG --dataset fico --data-dir processed --depth 4 --penalty 0.01 --output output/fico.json
```

Before writing the NPZ, the encoder checks the dimensions, numerical contents, column names and label names against the stored array digest. Different ZIP compression or metadata can change a file checksum while leaving all four arrays identical.
