# Data

This project uses the Kaggle dataset
**[Housing Prices in Metropolitan Areas of India](https://www.kaggle.com/datasets/ruchi798/housing-prices-in-metropolitan-areas-of-india)**
by Ruchi Bhatia (licence: CC0 Public Domain). It holds about 33,000 flat listings scraped around 2020.

The six CSVs are included here, as the CC0 licence allows, so the project and the deployed app run as soon as you clone.
To get them yourself: open the link above, click **Download** → **Download dataset as zip** (about 275 kB)
and copy the six CSV files into this `data/` folder.

Layout:

```
data/
├── README.md
├── Bangalore.csv
├── Chennai.csv
├── Delhi.csv
├── Hyderabad.csv
├── Kolkata.csv
└── Mumbai.csv
```

## Columns

| Column | Meaning |
|---|---|
| `Price` | asking price in ₹ (the target) |
| `Area` | area in square feet |
| `Location` | locality inside the city |
| `No. of Bedrooms` | BHK |
| `Resale` | 1 = resale, 0 = new |
| 35 amenity columns (`Gymnasium`, `LiftAvailable`, `CarParking` …) | 1 = yes, 0 = no, **9 = not mentioned in the listing** |

The city comes from the file name; `load_data()` adds it as a `City` column.
