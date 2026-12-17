import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RAW_FILE = "USA_cars_datasets.csv"
OUT_FILE = "cars_preprocessed.csv"
REFERENCE_YEAR = 2020
PREMIUM = {"bmw", "mercedes-benz", "audi", "lexus", "infiniti", "acura",
           "cadillac", "land rover", "maserati", "jaguar", "lincoln"}
NOT_PASSENGER = {"peterbilt", "heartland", "harley-davidson"}


def load_raw(path=RAW_FILE):
    return pd.read_csv(path)


def clean(raw):
    log = []
    df = raw.drop(columns=["Unnamed: 0"]).copy()
    log.append(("Start", len(df)))

    # 1. duplicates: same VIN and lot number means the same listing twice
    df = df.drop_duplicates(subset=["vin", "lot"], keep="first")
    log.append(("Remove duplicate listings (same VIN and lot)", len(df)))

    # 2. invalid VIN: modern VINs have 17 characters, the data uses 19 with a prefix, one has 15
    df = df[df["vin"].str.len() == 19]
    log.append(("Remove record with malformed VIN", len(df)))

    # 3. scope: keep passenger vehicles only
    df = df[~df["brand"].isin(NOT_PASSENGER)]
    log.append(("Remove trucks, RVs and motorcycles", len(df)))

    # 4. salvage-title lots follow a different pricing regime
    df = df[df["title_status"] == "clean vehicle"]
    log.append(("Keep clean-title vehicles only", len(df)))

    # 5. typo: brand name was cut off at the first space
    df["brand"] = df["brand"].str.strip().str.lower().replace({"land": "land rover"})

    # 6. data types
    df["year"] = df["year"].astype(int)
    df["price"] = df["price"].astype(int)

    # 7. hidden missing mileage values: 0, 999999 and near-zero readings on older cars
    bad_mileage = (df["mileage"] == 0) | (df["mileage"] >= 999999) | \
                  ((df["mileage"] <= 10) & (df["year"] <= 2019))
    n_bad_mileage = int(bad_mileage.sum())
    df.loc[bad_mileage, "mileage"] = np.nan
    by_year = df.groupby("year")["mileage"].transform("median")
    df["mileage"] = df["mileage"].fillna(by_year).fillna(df["mileage"].median())
    df["mileage"] = df["mileage"].round().astype(int)

    # 8. placeholder prices
    df = df[df["price"] >= 500]
    log.append(("Remove placeholder prices under $500", len(df)))

    df = df[["price", "brand", "model", "year", "mileage"]].reset_index(drop=True)
    return df, log, n_bad_mileage


def add_features(df):
    out = df.copy()
    out["age"] = REFERENCE_YEAR - out["year"]
    out["log_mileage"] = np.log1p(out["mileage"])
    out["miles_per_year"] = out["mileage"] / out["age"].clip(lower=1)
    out["is_premium"] = out["brand"].isin(PREMIUM).astype(int)
    counts = out["brand"].value_counts()
    keep = counts[counts >= 10].index
    out["brand_group"] = out["brand"].where(out["brand"].isin(keep), "other")
    return out


def vif(frame):
    x = frame.values.astype(float)
    x = (x - x.mean(axis=0)) / x.std(axis=0)
    result = {}
    for i, col in enumerate(frame.columns):
        y = x[:, i]
        others = np.delete(x, i, axis=1)
        beta, *_ = np.linalg.lstsq(others, y, rcond=None)
        resid = y - others @ beta
        r2 = 1 - (resid @ resid) / (y @ y)
        result[col] = np.inf if r2 > 0.999999 else 1 / (1 - r2)
    return pd.Series(result)


def evaluate(model, X, y_log, y_usd, seed=42):
    cv = KFold(5, shuffle=True, random_state=seed)
    pred = np.expm1(cross_val_predict(model, X, y_log, cv=cv))
    ss_res = ((y_usd - pred) ** 2).sum()
    ss_tot = ((y_usd - y_usd.mean()) ** 2).sum()
    return {"r2": 1 - ss_res / ss_tot, "mae": np.abs(y_usd - pred).mean()}, pred


def boosting():
    return GradientBoostingRegressor(n_estimators=150, max_depth=3, learning_rate=0.05,
                                     subsample=0.8, random_state=42)


def make_model(numeric, categorical, reg):
    parts = []
    if numeric:
        parts.append(("num", StandardScaler(), numeric))
    if categorical:
        parts.append(("cat", OneHotEncoder(handle_unknown="ignore"), categorical))
    return Pipeline([("prep", ColumnTransformer(parts)), ("reg", reg)])


if __name__ == "__main__":
    raw = load_raw()
    print(f"Raw data: {raw.shape[0]} rows, {raw.shape[1]} columns")
    print(f"Null cells: {int(raw.isna().sum().sum())}")

    df, log, n_bad = clean(raw)
    print("\nCleaning steps")
    for step, n in log:
        print(f"  {step:<50}{n:>6} rows")
    print(f"  Mileage values replaced with the model-year median: {n_bad}")

    feats = add_features(df)
    y_usd = feats["price"].values.astype(float)
    y_log = np.log1p(y_usd)

    print("\nMulticollinearity check (VIF)")
    cand = ["year", "age", "mileage", "log_mileage", "miles_per_year", "is_premium"]
    print(vif(feats[cand]).round(1).to_string())
    kept = ["age", "log_mileage", "miles_per_year", "is_premium"]
    print("After dropping year and mileage")
    print(vif(feats[kept]).round(1).to_string())

    scaled = StandardScaler().fit_transform(feats[kept])
    pca = PCA().fit(scaled)
    print("\nPCA explained variance:", np.round(pca.explained_variance_ratio_, 3))

    print("\nModel comparison (5-fold cross-validation, price in USD)")
    top_models = feats["model"].value_counts().head(25).index
    feats["model_group"] = feats["model"].where(feats["model"].isin(top_models), "other")
    candidates = {
        "Linear regression, raw year + mileage + brand": make_model(["year", "mileage"], ["brand_group"], LinearRegression()),
        "Gradient boosting, raw year + mileage + brand": make_model(["year", "mileage"], ["brand_group"], boosting()),
        "Gradient boosting, engineered features": make_model(kept, ["brand_group"], boosting()),
        "Gradient boosting, 3 PCA components + brand": Pipeline([
            ("prep", ColumnTransformer([
                ("pca", make_pipeline(StandardScaler(), PCA(n_components=3)), kept),
                ("cat", OneHotEncoder(handle_unknown="ignore"), ["brand_group"])])),
            ("reg", boosting())]),
        "Reference: engineered features + vehicle model": make_model(kept, ["brand_group", "model_group"], boosting()),
    }
    for name, m in candidates.items():
        s, _ = evaluate(m, feats, y_log, y_usd)
        print(f"  {name:<48} R2 {s['r2']:.3f}   MAE ${s['mae']:,.0f}")

    final = candidates["Gradient boosting, engineered features"]
    X_tr, X_te, y_tr, y_te = train_test_split(feats, y_log, test_size=0.2, random_state=42)
    final.fit(X_tr, y_tr)
    test_pred = np.expm1(final.predict(X_te))
    test_true = np.expm1(y_te)
    print(f"\nHeld-out test: MAE ${np.abs(test_pred - test_true).mean():,.0f}")

    final.fit(feats, y_log)

    def predict_price(year, brand, mileage):
        row = add_features(pd.DataFrame({"price": [0], "brand": [brand.lower()],
                                         "year": [year], "mileage": [mileage]}))
        row["brand_group"] = row["brand"].where(row["brand"].isin(feats["brand_group"].unique()), "other")
        return float(np.expm1(final.predict(row)[0]))

    print("\nExample predictions")
    for y, b, m in [(2018, "ford", 40000), (2016, "nissan", 70000), (2019, "bmw", 25000)]:
        print(f"  {y} {b.title()}, {m:,} miles -> ${predict_price(y, b, m):,.0f}")

    dummies = pd.get_dummies(feats["brand_group"], prefix="brand").astype(int)
    final_df = pd.concat([feats[["price"] + kept], dummies], axis=1)
    final_df["log_mileage"] = final_df["log_mileage"].round(4)
    final_df["miles_per_year"] = final_df["miles_per_year"].round(1)
    final_df.to_csv(OUT_FILE, index=False)
    print(f"\nSaved {OUT_FILE}: {final_df.shape[0]} rows, {final_df.shape[1]} columns")
