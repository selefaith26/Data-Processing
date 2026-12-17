# Data Processing Benchmark - Used Car Price Model

Ortasele N Aisuan | CST-585 Advanced Applications in AI | Grand Canyon University

This project prepares a public used-car dataset for machine learning and builds a model that estimates a car's price in US dollars from its year, brand, and mileage. The PowerPoint is written for the CEO of Hydronalix.

## Files

| File | What it is |
|---|---|
| Data_Processing_Presentation_Ortasele_A.pptx | 15-slide presentation with speaker notes |
| car_price_preprocessing.py | Python script: cleaning, new features, multicollinearity check, PCA, model, example predictions |
| USA_cars_datasets.csv | Original dataset (2,499 rows, 13 columns) |
| cars_preprocessed.csv | Final preprocessed dataset (2,327 rows, 20 columns) |

## Data source

USA Cars Dataset, a public dataset on Kaggle. The listings were scraped from the AuctionExport.com car auction site.

## What the script does

1. Loads the raw file.
2. Cleans it: removes duplicates, a malformed VIN record, non-passenger vehicles, salvage-title cars, and placeholder prices; fixes the brand typo "land" to "land rover"; fixes data types; replaces impossible mileage with the median mileage of the same model year.
3. Creates new features: age, log_mileage, miles_per_year, is_premium, and brand_group.
4. Checks multicollinearity with the variance inflation factor (VIF) and drops year and mileage.
5. Runs PCA on the four numeric features as an unsupervised check.
6. Trains a gradient boosting model (supervised) and compares it with other versions using 5-fold cross-validation.
7. Prints example predictions and saves the final dataset to cars_preprocessed.csv.

## How to run

1. Put car_price_preprocessing.py and USA_cars_datasets.csv in the same folder.
2. Install the packages: `pip install pandas numpy scikit-learn`
3. Run: `python car_price_preprocessing.py`

The script prints the cleaning log, the VIF scores, the PCA variance, the model comparison, and three example predictions. It rewrites cars_preprocessed.csv. It was tested with Python 3, pandas 3.0, NumPy 2.5, and scikit-learn 1.9.

## Predicting a price

Inside the script, the function `predict_price(year, brand, mileage)` returns an estimated price in USD. For example, a 2018 Ford with 40,000 miles is estimated at about $18,199.

## Main results

- 2,499 listings became 2,327 after cleaning (93 percent kept).
- The VIF went from infinite (year and age) to a maximum of 3.4 after dropping year and mileage.
- The typical price error is about $6,800 in 5-fold cross-validation and about $7,000 on held-out cars.
- Year, brand, and mileage explain about 30 percent of price differences. Adding the vehicle model raises that to about 51 percent.

## Scope note

The assignment text mentions the likelihood of a purchase, but the dataset lists cars, not shoppers. The model therefore estimates price, as the task section and rubric specify.
