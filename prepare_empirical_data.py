from pathlib import Path

import numpy as np
import pandas as pd

from simulator import calculate_et0

ROOT = Path("empirical_validation")
RAW = ROOT / "raw_data"
OUT = ROOT / "prepared"

OUT.mkdir(parents=True, exist_ok=True)

YEARS = range(2008, 2012)
LATITUDE = 40 + 26 / 60

TREATMENTS = {
    1: 100,
    2: 85,
    3: 75,
    4: 70,
    5: 55,
    6: 40,
}


def load_weather(year):
    path = RAW / f"LIRF Weather {year}.xlsx"

    df = pd.read_excel(
        path,
        sheet_name="Daily",
        header=3,
    )
    df["Precip"] = pd.to_numeric(df["Precip"], errors="coerce")

    df["DlyRain"] = pd.to_numeric(df["DlyRain"], errors="coerce")

    missing_precip = df["Precip"].isna()

    df["Precip"] = df["Precip"].fillna(df["DlyRain"])

    print(f"{year}: Station rainfall fallback used on {missing_precip.sum()} rows")
    df = df.rename(
        columns={
            "AirTemp_Max": "MaxTemp",
            "AirTemp_Min": "MinTemp",
            "Precip": "Precipitation",
            "ETo": "MeasuredReferenceET",
        }
    )

    columns = [
        "Date",
        "MinTemp",
        "MaxTemp",
        "Precipitation",
        "MeasuredReferenceET",
    ]

    df = df[columns].copy()

    df["Date"] = pd.to_datetime(df["Date"], format="mixed", errors="coerce")

    df = df.dropna(subset=["Date"])

    for col in columns[1:]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = (
        df[
            df["Date"].between(
                f"{year}-04-01",
                f"{year}-11-30",
            )
        ]
        .sort_values("Date")
        .reset_index(drop=True)
    )

    assert len(df) == 244
    assert not df["Date"].duplicated().any()

    required = [
        "MinTemp",
        "MaxTemp",
        "Precipitation",
    ]
    missing = df[df[required].isna().any(axis=1)]

    if not missing.empty:
        print(f"\nMISSING WEATHER DATA: {year}")

        print(
            missing[["Date", "MinTemp", "MaxTemp", "Precipitation"]].to_string(
                index=False
            )
        )

        print("\nMissing values by column:")
        print(df[required].isna().sum())
    if year == 2011:
        mask = (df["Date"] == pd.Timestamp("2011-08-11")) & df["MinTemp"].isna()

        df.loc[mask, "MinTemp"] = 12.97

        if mask.any():
            print("Recovered 2011-08-11 MinTemp: 12.97 C")
    assert not df[required].isna().any().any(), f"Missing weather values in {year}"

    assert (df["MaxTemp"] >= df["MinTemp"]).all()
    assert (df["Precipitation"] >= 0).all()

    # Preserve consistency with V6 training.
    df["ReferenceET"] = calculate_et0(df, LATITUDE)

    df["Year"] = year

    return df


def load_yields(year):
    path = RAW / f"LIRF Maize {year} r1_0.xlsx"

    df = pd.read_excel(
        path,
        sheet_name="Seasonal",
        header=None,
    )

    # Treatment means in the 2008 workbook.
    rows = df.iloc[6:12, [0, 7, 8]].copy()

    rows.columns = [
        "Treatment",
        "CommercialYieldKgHa",
        "DryYieldKgHa",
    ]

    rows = rows.apply(pd.to_numeric, errors="coerce")

    assert rows["Treatment"].tolist() == [1, 2, 3, 4, 5, 6], (
        f"Unexpected treatment layout: {year}"
    )

    assert not rows.isna().any().any()

    # Confirm the conversion from 15.5% moisture
    # to dry grain weight.
    assert np.allclose(
        rows["DryYieldKgHa"],
        rows["CommercialYieldKgHa"] * 0.845,
        rtol=0.005,
    ), f"Unexpected yield units: {year}"

    rows["Treatment"] = rows["Treatment"].astype(int)

    rows["ObservedYield"] = rows["DryYieldKgHa"] / 1000

    rows["Year"] = year

    return rows


def load_treatment(year, treatment):
    path = RAW / f"LIRF Maize {year} r1_0.xlsx"

    df = pd.read_excel(
        path,
        sheet_name=f"Tmnt{treatment}",
        header=None,
    )

    # Verify column positions before extraction.
    assert df.iloc[2, 0] == "DOY"
    assert df.iloc[2, 1] == "Precip"
    assert df.iloc[2, 2] == "Irrig"
    assert df.iloc[2, 25] == "ETc"

    df = df.iloc[4:, [0, 1, 2, 25]].copy()

    df.columns = [
        "DOY",
        "FieldPrecipitation",
        "Irrigation",
        "EstimatedETc",
    ]

    df = df.apply(pd.to_numeric, errors="coerce")

    df = df[df["DOY"].between(1, 366)].copy()

    assert not df.empty
    assert not df["DOY"].duplicated().any()

    df["DOY"] = df["DOY"].astype(int)

    df["Date"] = pd.Timestamp(f"{year}-01-01") + pd.to_timedelta(
        df["DOY"] - 1, unit="D"
    )

    # Blank irrigation cells indicate days
    # without irrigation applications.
    df["Irrigation"] = df["Irrigation"].fillna(0)

    # The methodology identifies 21 mm of sprinkler
    # irrigation recorded as precipitation in 2008.
    if year == 2008:
        mask = df["DOY"] == 142

        assert mask.sum() == 1
        assert (df.loc[mask, "FieldPrecipitation"] >= 21).all()

        df.loc[mask, "Irrigation"] += 21
        df.loc[mask, "FieldPrecipitation"] -= 21

    assert (df["Irrigation"] >= 0).all()

    df["Year"] = year
    df["Treatment"] = treatment

    return df


weather_records = []
daily_records = []
seasonal_records = []

for year in YEARS:
    print(f"\nPROCESSING {year}")

    weather = load_weather(year)
    weather_records.append(weather)

    yields = load_yields(year)

    for treatment, percentage in TREATMENTS.items():
        daily = load_treatment(year, treatment)
        daily_records.append(daily)

        observed_yield = yields.loc[
            yields["Treatment"] == treatment,
            "ObservedYield",
        ].iloc[0]

        observed_water = daily["Irrigation"].sum()

        estimated_et = daily["EstimatedETc"].sum(min_count=1)

        utility = observed_yield / 15 - 0.5 * observed_water / 1000

        seasonal_records.append(
            {
                "Region": "greeley",
                "Year": year,
                "Treatment": treatment,
                "CropWaterRequirementPercent": percentage,
                "ObservedYield": observed_yield,
                "ObservedIrrigation": observed_water,
                "EstimatedETc": estimated_et,
                "ObservedUtility": utility,
            }
        )

        print(
            f"T{treatment}: "
            f"Yield={observed_yield:.3f} t/ha | "
            f"Irrigation={observed_water:.2f} mm | "
            f"Utility={utility:.5f}"
        )


weather = pd.concat(weather_records, ignore_index=True)

daily = pd.concat(daily_records, ignore_index=True)

seasonal = pd.DataFrame(seasonal_records)

assert len(seasonal) == 24

assert not seasonal.duplicated(["Year", "Treatment"]).any()

weather.to_csv(OUT / "empirical_weather.csv", index=False)

daily.to_csv(OUT / "empirical_daily.csv", index=False)

seasonal.to_csv(OUT / "empirical_seasonal.csv", index=False)

print("\nEMPIRICAL DATA PREPARATION COMPLETE")

print("Weather records:", len(weather))
print("Daily treatment records:", len(daily))
print("Seasonal treatment means:", len(seasonal))

print("\nOBSERVED AGRICULTURAL OUTCOMES")

print(seasonal.to_string(index=False))
