# Dataset

Place a CSV named **`cars.csv`** in this folder.

Recommended: Kaggle -> search **"Vehicle dataset from CarDekho"** -> download and rename either
`CAR DETAILS FROM CAR DEKHO.csv` or `Car details v3.csv` to `cars.csv`.

Required columns (extra columns are ignored):

| column | example |
|---|---|
| name | Maruti Swift Dzire VDI |
| year | 2014 |
| selling_price | 450000 (INR) |
| km_driven | 70000 |
| fuel | Diesel |
| seller_type | Individual |
| transmission | Manual |
| owner | First Owner |

Then run `python train.py`. Without this file the app falls back to synthetic DEMO data.
