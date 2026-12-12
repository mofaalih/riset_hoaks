# Data

The data are **not** included in this repository. The dataset licence allows research and
education use only and does not allow public redistribution.

1. Download the Kaggle dataset "Deteksi Berita Hoaks Indo Dataset" by Mochamad Abdul Azis
   (doi: [10.34740/kaggle/ds/7385679](https://doi.org/10.34740/kaggle/ds/7385679)).
2. From the folder `Cleaned Dataset V3`, take `tbh_cleaned_v3.csv` (TurnBackHoax subset,
   11,816 rows, columns `url, judul, narasi, hoax, clean_text`).
3. Put it in this folder (`data/tbh_cleaned_v3.csv`) and set in `config.yaml`:

   ```yaml
   data:
     path: "data/tbh_cleaned_v3.csv"
   ```

   The default in `config.yaml` (`../Cleaned Dataset V3/tbh_cleaned_v3.csv`) points to the
   authors' local folder layout.

Do not commit the CSV. `.gitignore` already excludes `data/*`, `*.csv` and `*.npy`.
