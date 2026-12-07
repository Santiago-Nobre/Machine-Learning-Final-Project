"""Shared code for the notebooks in comparison_80/ (built by P3, 7 Dec).

Every notebook in this folder runs `from common import *`, so they all use exactly the same:
- data: cleaning v1 as frozen in MLXX_NB1_MAIN.ipynb section 1 (the cells are pasted below unchanged);
- split: the NB1 3.10 / work_P3_aircraft 3.2 split, 80% to make every choice, 20% test set scored once;
- folds: the shared CV, applied to the 80%;
- threshold: Team Plan 5.5 on the out-of-fold predictions of the 80% (work_P3_aircraft 3.7);
- test score: fit on the 80%, score the 20% once at that threshold (work_P3_aircraft 3.8).

Each model's out-of-fold scores (80%) and test scores (20%) are saved in scores/, for compare_all.ipynb and the ensembles.
"""
import json, pathlib, warnings

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE.parent / "project"          # learn.csv and predict.csv
SCORES = HERE / "scores"                 # saved out-of-fold and test scores, one file per model
warnings.filterwarnings("ignore", category=FutureWarning)

# ---- SHARED SETUP: identical in every notebook, do not change without telling the team ----
import time
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.compose import make_column_transformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import f1_score

GROUP = "XX"            # our two-digit group number
SEED = 42               # the ONLY seed. Use random_state=SEED everywhere
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)   # same folds for everyone
print("numpy", np.__version__, "| pandas", pd.__version__, "| sklearn", sklearn.__version__)

learn = pd.read_csv(DATA / "learn.csv")       # the data in project/, next to this folder
predict = pd.read_csv(DATA / "predict.csv")

import re                                                     # 1.3: manufacturer names
from sklearn.linear_model import LogisticRegression           # reference model 1 (Team Plan §4)
from sklearn.ensemble import HistGradientBoostingClassifier   # reference model 2 (Team Plan §4)


# ---- cleaning v1: MLXX_NB1_MAIN.ipynb section 1, cells pasted unchanged ----
CLEAN_VERSION = "v1"    # frozen on 5 Dec: no more changes to clean() unless the whole team agrees

def clean_v0(df):
    df = df.copy()
    text_cols = df.select_dtypes(include=["object", "string"]).columns.drop("row_id")
    for c in text_cols:
        df[c] = df[c].str.strip().str.upper()      # fixes air/AIR, y/Y, ...
    return df.drop(columns=["ev_country"])          # constant column: always USA

# P2: clean_weather(), unchanged from work_P2_weather (28 Nov)
def clean_weather(df):
    df = df.copy()

    # Dropped columns
    # gust_ind is inconsistent with gust_kts; wx_temp_c duplicates wx_temp (deg C)
    df = df.drop(columns=['gust_ind', 'wx_temp_c'], errors='ignore')

    # Categorical columns: missing means unknown
    df['light_cond'] = df['light_cond'].fillna('NR')
    df['wx_cond_basic'] = df['wx_cond_basic'].fillna('UNK')
    df['sky_cond_ceil'] = df['sky_cond_ceil'].fillna('UNK')
    df['sky_cond_nonceil'] = df['sky_cond_nonceil'].fillna('UNK')

    # sky_ceil_ht: above 45000 ft is impossible, no ceiling means no ceiling height
    df.loc[df['sky_ceil_ht'] > 45000, 'sky_ceil_ht'] = np.nan
    df.loc[df['sky_cond_ceil'] == 'NONE', 'sky_ceil_ht'] = np.nan

    # vis_sm
    df.loc[df['vis_sm'] > 100, 'vis_sm'] = np.nan

    # wx_temp: within -80 to 134 F
    oob_temp = (df['wx_temp'] < -80) | (df['wx_temp'] > 134)
    df.loc[oob_temp, 'wx_temp'] = np.nan

    # wx_dew_pt
    # must be within -80 to 90 F
    crit_vals = (df['wx_dew_pt'] < -80) | (df['wx_dew_pt'] > 90)
    df.loc[crit_vals, 'wx_dew_pt'] = np.nan

    # dew point above temperature:
    high_dew = df['wx_dew_pt'] > df['wx_temp']
    clear_vis = (df['vis_sm'] >= 7) & (df['sky_cond_ceil'] == 'NONE')
    diff_cap = high_dew & ~clear_vis & ((df['wx_dew_pt'] - df['wx_temp']) <= 2)

    df.loc[high_dew & clear_vis, 'wx_dew_pt'] = np.nan
    df.loc[diff_cap, 'wx_dew_pt'] = df.loc[diff_cap, 'wx_temp']
    df.loc[high_dew & ~clear_vis & ~diff_cap, 'wx_dew_pt'] = np.nan

    # wind_dir_deg: no wind means no direction
    df.loc[df['wind_vel_kts'] == 0, 'wind_dir_deg'] = np.nan

    # wind_vel_kts within 0-100
    crit_vals = (df['wind_vel_kts'] < 0) | (df['wind_vel_kts'] > 100)
    df.loc[crit_vals, 'wind_vel_kts'] = np.nan

    # gust_kts
    # must be within 0-150, must exceed wind speed, no gusts if no wind
    impos_vals = (df['gust_kts'] < 0) | (df['gust_kts'] > 150)
    crit_vals = (((df['gust_kts'] < df['wind_vel_kts']) & (df['gust_kts'] != 0))
                 | ((df['wind_vel_kts'] == 0) & (df['gust_kts'] != 0)))
    df.loc[impos_vals | crit_vals, 'gust_kts'] = np.nan

    # altimeter
    # divide values >2000 by 10, then must be within 26.3-31.9
    div100 = df['altimeter'] > 2000
    df.loc[div100, 'altimeter'] = (df.loc[div100, 'altimeter'] / 100).round(2)
    oob_alt = (df['altimeter'] > 31.9) | (df['altimeter'] < 26.3)
    df.loc[oob_alt, 'altimeter'] = np.nan

    return df

# P3: clean_aircraft(), unchanged from the HANDOVER of work_P3_aircraft (23 Nov)

# words at the END of a name that are not part of who the company is (removed repeatedly)
TRAILING = {
    # legal forms
    "INC", "INCORPORATED", "CO", "CORP", "COR", "CORPORATION", "COMPANY", "LTD", "LIMITED", "LLC",
    "GMBH", "AG", "KG", "SA", "SAS", "AS", "SRL", "SRO", "SPOL", "DOO", "PTY", "SP", "ZOO",   # SP ZOO = Polish sp. z o.o.
    # words that describe what the company makes
    "AIRCRAFT", "AIRPLANE", "ACFT", "AVIATION", "AVN", "AERO", "HELICOPTER", "HELICOPTERS", "HELI",
    "BALLOONS", "SAILPLANES", "INDUSTRIES", "INDUSTRIE", "INDUSTRY", "IND", "FLUGZEUGBAU", "WERKE",
    # country of the branch
    "US", "USA", "CANADA", "FRANCE", "DEUTSCHLAND",
}
# NOT in the list on purpose: INTERNATIONAL (would merge Aerostar International, balloons,
# with Aerostar Aircraft, planes) and DESIGN (would turn FLIGHT DESIGN into FLIGHT)
LEADING = {"AB", "THE"}   # words at the START of a name (AB = Lithuanian/Swedish legal form)

# names fixed BEFORE the stripping, because stripping them would merge two different companies:
# Aerostar S.A. is a Romanian maker (1-engine 2-seaters, ~360 HP); without this, "AEROSTAR S A"
# would become "AEROSTAR", the name also used for the Piper Aerostar twin and for Aerostar balloons
KEEP_APART = {
    "AEROSTAR SA": "AEROSTAR ROMANIA", "AEROSTAR S A": "AEROSTAR ROMANIA",
    "SC AEROSTAR SA": "AEROSTAR ROMANIA", "S C AEROSTAR S A": "AEROSTAR ROMANIA",
}

# companies that were renamed or are written in two different ways
ALIASES = {
    "BEECHCRAFT": "BEECH", "HAWKER BEECHCRAFT": "BEECH", "HAWKER BEECH": "BEECH",
    "BELL HELICOPTER TEXTRON": "BELL", "BELL TEXTRON": "BELL",
    "NEW PIPER": "PIPER",
    "DE HAVILLAND": "DEHAVILLAND",
    "ALEXANDER SCHLEICHER": "SCHLEICHER", "SCHLEICHER ALEXANDER": "SCHLEICHER", "A SCHLEICHER": "SCHLEICHER",
    "SCHEMPP HIRTH K G": "SCHEMPP HIRTH",
    "BURKHART GROB": "GROB",
    "AMERICAN EUROCOPTER": "EUROCOPTER",
    "GRUMMAN ACFT ENG": "GRUMMAN",
    "CIRRUS DESIGN": "CIRRUS",
    "CUB CRAFTERS": "CUBCRAFTERS",
    "MOONEY INTERNATIONAL": "MOONEY", "ROCKWELL INTERNATIONAL": "ROCKWELL",
}

def normalise_make(name):
    """One spelling per manufacturer. Fixed rules only, nothing learned from the data."""
    if pd.isna(name):
        return name                                  # missing stays missing (handled in 1.2)
    s = name.upper().replace("A/C", " AIRCRAFT ")
    s = re.split(r"\bDBA\b", s)[-1]                  # "X DBA Y" = X doing business as Y, keep the brand Y
    s = re.sub(r"[.']", "", s)                       # S.R.O. -> SRO, VAN'S -> VANS
    s = re.sub(r"[^A-Z0-9 ]", " ", s)                # SCHEMPP-HIRTH -> SCHEMPP HIRTH
    s = " ".join(s.split())
    if s in KEEP_APART:
        return KEEP_APART[s]
    words = s.split()
    while len(words) > 1:                            # always keep at least one word
        if words[-1] in TRAILING:
            words.pop()
            continue
        # legal forms written as separate letters instead of with dots: S A, A S, S R O, D O O, U S
        for n in (3, 2):
            tail = words[-n:]
            if len(words) > n and all(len(w) == 1 for w in tail) and "".join(tail) in TRAILING:
                del words[-n:]
                break
        else:
            break                                    # nothing more to remove
    while len(words) > 1 and words[0] in LEADING:
        words.pop(0)
    s = " ".join(words)
    return ALIASES.get(s, s)


AIRCRAFT_STEPS = ["names", "make_missing", "num_eng_unpowered", "num_eng_balloon_none", "num_eng_zero_powered", "sportine", "num_eng_jets",
                  "carb_no_engine", "carb_turbine", "carb_turbine_mistakes", "carb_unknown",
                  "eng_type_carb_piston", "eng_type_balloon", "eng_type_no_engine", "eng_type_unknown",
                  "eng_power_zero", "eng_power_no_engine", "eng_power_impossible", "eng_power_split",
                  "seats_impossible", "year_impossible", "year_after_accident",
                  "feat_unmanned", "feat_total_power", "feat_turbine"]   # the last three ADD columns (features)
FEATURE_STEPS = ["feat_unmanned", "feat_total_power", "feat_turbine"]

THRUST_TYPES = ["TF", "TJ", "GTFN", "HR"]   # eng_power is pounds of thrust
SHAFT_TYPES = ["REC", "TP", "TS", "ELEC"]   # eng_power is horsepower

def clean_aircraft(df, steps=AIRCRAFT_STEPS):
    """P3 cleaning. `steps` lets us switch fixes on one at a time to measure each one."""
    df = df.copy()
    if "names" in steps:                  # 1.1: one spelling per manufacturer
        df["acft_make"] = df["acft_make"].map(normalise_make)
    if "make_missing" in steps:           # 1 missing make -> UNKNOWN instead of the imputer's CESSNA
        df["acft_make"] = df["acft_make"].fillna("UNKNOWN")
    if "num_eng_unpowered" in steps:      # gliders/balloons with no engine type -> 0 engines
        unpowered = df["acft_category"].isin(["GLI", "BALL"]) & (df["eng_type"].fillna("NONE") == "NONE")
        df.loc[df["num_eng"].isna() & unpowered, "num_eng"] = 0
    if "num_eng_balloon_none" in steps:   # balloon with eng_type NONE but 1+ engines (burners) -> 0
        balloon_none = (df["acft_category"] == "BALL") & (df["eng_type"] == "NONE") & (df["num_eng"] > 0)
        df.loc[balloon_none, "num_eng"] = 0
    if "num_eng_zero_powered" in steps:   # 0 engines but a real engine type (Weatherly) -> 1
        has_engine = df["eng_type"].notna() & ~df["eng_type"].isin(["NONE", "UNK"])
        df.loc[(df["num_eng"] == 0) & has_engine, "num_eng"] = 1
    if "sportine" in steps:               # glider maker filed as AIR -> GLI (needs "names" first)
        df.loc[df["acft_make"] == "SPORTINE AVIACIJA", "acft_category"] = "GLI"
    if "num_eng_jets" in steps:           # missing count on turbofans / big turbojets -> 2
        turbofan = df["eng_type"] == "TF"
        big_turbojet = (df["eng_type"] == "TJ") & (df["total_seats"] >= 10)
        df.loc[df["num_eng"].isna() & (turbofan | big_turbojet), "num_eng"] = 2
    if "carb_no_engine" in steps:         # no engine or electric motor -> no carburettor/injection (needs the num_eng steps first)
        no_fuel_system = (df["num_eng"] == 0) | (df["eng_type"] == "ELEC")
        df.loc[df["carb_fuel_injection"].isna() & no_fuel_system, "carb_fuel_injection"] = "NONE"
    if "carb_turbine" in steps:           # missing carb on a turbine -> FINJ (496 of 499 known turbines are FINJ)
        turbine = df["eng_type"].isin(["TS", "TF", "TP", "TJ", "GTFN"])
        df.loc[df["carb_fuel_injection"].isna() & turbine, "carb_fuel_injection"] = "FINJ"
    if "carb_turbine_mistakes" in steps:  # turbine recorded with a carburettor (3 rows) -> FINJ
        turbine = df["eng_type"].isin(["TS", "TF", "TP", "TJ", "GTFN"])
        df.loc[turbine & (df["carb_fuel_injection"] == "CARB"), "carb_fuel_injection"] = "FINJ"
    if "carb_unknown" in steps:           # whatever is still missing (pistons, unknown engines) -> UNK; must be the LAST carb step
        df["carb_fuel_injection"] = df["carb_fuel_injection"].fillna("UNK")
    if "eng_type_carb_piston" in steps:   # carburettor but no/unknown engine type -> piston (only pistons have carbs)
        carb_piston = (df["carb_fuel_injection"] == "CARB") & (df["eng_type"].isna() | (df["eng_type"] == "UNK"))
        df.loc[carb_piston, "eng_type"] = "REC"
    if "eng_type_balloon" in steps:       # balloon with no engine type but an engine count (burners) -> no engine at all
        balloon_missing = (df["acft_category"] == "BALL") & df["eng_type"].isna() & (df["num_eng"] > 0)
        df.loc[balloon_missing, ["eng_type", "num_eng", "carb_fuel_injection"]] = ["NONE", 0, "NONE"]
    if "eng_type_no_engine" in steps:     # 0 engines and no engine type -> NONE
        df.loc[df["eng_type"].isna() & (df["num_eng"] == 0), "eng_type"] = "NONE"
    if "eng_type_unknown" in steps:       # whatever is still missing -> UNK; must be the LAST eng_type step
        df["eng_type"] = df["eng_type"].fillna("UNK")
    if "eng_power_zero" in steps:         # 0 power is a missing value written as 0 (no engineless row has a power value)
        df.loc[df["eng_power"] == 0, "eng_power"] = np.nan
    if "eng_power_no_engine" in steps:    # no engine -> 0 power, instead of the imputer's ~190 HP (needs the num_eng steps first)
        df.loc[df["num_eng"] == 0, "eng_power"] = 0
    if "eng_power_impossible" in steps:   # more than any engine of that type can give -> NaN
        t, p = df["eng_type"], df["eng_power"]
        impossible = (((t == "TF") & (p > 135_000))      # biggest jet engine ever built: GE9X, about 134,000 lbs
                    | ((t == "TS") & (p > 12_000))       # biggest turboshaft ever built: about 11,400 HP
                    | ((t == "TP") & (p > 7_000))        # biggest US civil turboprops: about 5,000 HP
                    | ((t == "REC") & (df["acft_category"] == "HELI") & (p > 1_600)))   # biggest piston helicopter engine: about 1,500 HP
        df.loc[impossible, "eng_power"] = np.nan
    if "eng_power_split" in steps:        # one column per unit, 0 where it doesn't apply; must be the LAST eng_power step
        t, p = df["eng_type"], df["eng_power"]
        df["eng_hp"] = np.where(t.isin(SHAFT_TYPES), p, np.where(t.isin(THRUST_TYPES) | (t == "NONE"), 0, np.nan))
        df["eng_thrust_lbs"] = np.where(t.isin(THRUST_TYPES), p, np.where(t.isin(SHAFT_TYPES) | (t == "NONE"), 0, np.nan))
        df = df.drop(columns="eng_power")   # replaced by eng_hp and eng_thrust_lbs: same information, one unit per column
    if "seats_impossible" in steps:       # more seats than the biggest airliner (A380: 853) -> NaN
        df.loc[df["total_seats"] > 853, "total_seats"] = np.nan
    if "year_impossible" in steps:        # built before the first powered flight (1903) -> NaN
        df.loc[df["acft_year"] < 1903, "acft_year"] = np.nan
    if "year_after_accident" in steps:    # built 2+ years after the accident -> NaN (reads ev_year, P4's column, without changing it)
        df.loc[df["acft_year"] > df["ev_year"] + 1, "acft_year"] = np.nan
    # ---- features: new columns built from the cleaned ones, so they come after every fix ----
    if "feat_unmanned" in steps:          # 0 seats and not a balloon = drone / unmanned aircraft (total_seats section)
        df["acft_unmanned"] = ((df["total_seats"] == 0) & (df["acft_category"] != "BALL")).astype(int)
    if "feat_total_power" in steps:       # eng_power is per engine (eng_power section) -> power of the whole aircraft (needs eng_power_split)
        df["eng_total_hp"] = df["eng_hp"] * df["num_eng"]
        df["eng_total_thrust_lbs"] = df["eng_thrust_lbs"] * df["num_eng"]
    if "feat_turbine" in steps:           # any turbine engine (Team Plan idea), incl. the rare GTFN
        df["acft_is_turbine"] = df["eng_type"].isin(["TP", "TS", "TF", "TJ", "GTFN"]).astype(int)
    return df

# P4: clean_pilot(), unchanged from section 7 of work_P4_pilot (5 Dec)
PILOT_STEPS = ["age_impossible", "apt_dist_feet", "apt_elev_placeholder", "apt_unknown",
               "unk_coded", "unk_new", "hour_missing"]

def clean_pilot(df, steps=PILOT_STEPS):
    """P4 cleaning: row-by-row fixes only (Team Plan 5.2). Input and output: the whole DataFrame, same rows.
    `steps` switches the rules on one at a time, to measure each one (section 8)."""
    df = df.copy()
    df["apt_dist"] = df["apt_dist"].astype(float)   # int -> float (decimals and NaN)
    if "age_impossible" in steps:        # 6.3: < 14 or > 100 is impossible
        df.loc[(df["pilot_age"] < 14) | (df["pilot_age"] > 100), "pilot_age"] = np.nan
    if "apt_dist_feet" in steps:         # 4.1: > 1000 are feet, not miles
        feet = df["apt_dist"] > 1000
        df.loc[feet, "apt_dist"] = df.loc[feet, "apt_dist"] / 5280
    if "apt_elev_placeholder" in steps:  # 4.2: 33333 / 30924 are placeholders (highest airport ~14,500 ft)
        df.loc[df["apt_elev"] > 15000, "apt_elev"] = np.nan
    if "apt_unknown" in steps:           # 4.3: no elevation + distance 0 = airport unknown (the flag carries the signal;
                                         #      the median imputer later refills the NaN distance with 0)
        unknown = df["apt_elev"].isna() & (df["apt_dist"] == 0)
        df["ev_apt_unknown"] = unknown.astype(int)
        df.loc[unknown, "apt_dist"] = np.nan
    if "unk_coded" in steps:             # 5.1, 6.4: these columns already have an UNK code
        for c in ["type_fly", "flt_plan_filed", "pilot_med_certf"]:
            df[c] = df[c].fillna("UNK")
    if "unk_new" in steps:               # 6.1, 6.2: missing is its own group
        for c in ["second_pilot", "pilot_sex"]:
            df[c] = df[c].fillna("UNK")
    if "hour_missing" in steps:          # 3.2: 19 rows, 68% fatal
        df["ev_hour_missing"] = df["ev_hour"].isna().astype(int)
    return df

def add_cross_features(df):
    """P1: features that mix columns from two groups. Row by row only, never uses fatal."""
    df = df.copy()
    # weather (P2) x flight plan (P4): instrument conditions with no flight plan filed
    # (NB0 8.4: 77.7% fatal vs 50.6% for IMC with a flight plan)
    df["x_imc_no_plan"] = ((df["wx_cond_basic"] == "IMC") & (df["flt_plan_filed"] == "NONE")) * 1
    return df

def clean(df):
    df = clean_v0(df)
    df = clean_weather(df)
    df = clean_aircraft(df)
    df = clean_pilot(df)
    return add_cross_features(df)

learn_c, predict_c = clean(learn), clean(predict)
X = learn_c.drop(columns=["row_id", "fatal"])
y = learn_c["fatal"]
X_predict = predict_c.drop(columns=["row_id"])

# the merge contract (Team Plan 5.2)
assert learn_c["row_id"].equals(learn["row_id"]) and predict_c["row_id"].equals(predict["row_id"]), "rows dropped or reordered!"
assert list(X.columns) == list(X_predict.columns), "learn and predict columns differ!"
assert (X.dtypes == X_predict.dtypes).all(), "learn and predict column types differ!"
print(CLEAN_VERSION, "| X:", X.shape, "| X_predict:", X_predict.shape)


# ---- MLXX_NB1_MAIN.ipynb 1.6 and 1.7: preprocessor, evaluate() and the two reference models, unchanged ----
def make_preprocessor(scale=True):
    """Imputation + encoding, fitted INSIDE each CV fold (no leakage).
    scale=True for distance/linear models (logreg, KNN, SVM); scale=False is fine for trees."""
    num_steps = [SimpleImputer(strategy="median")] + ([StandardScaler()] if scale else [])
    return make_column_transformer(
        (make_pipeline(*num_steps), make_column_selector(dtype_include="number")),
        (make_pipeline(SimpleImputer(strategy="most_frequent"),
                       OneHotEncoder(handle_unknown="infrequent_if_exist",
                                     min_frequency=20, sparse_output=False)),
         make_column_selector(dtype_exclude="number")),
    )

def evaluate(name, model, owner):
    """5-fold CV F1 on the shared folds. Copy the printed row into the results log."""
    t = time.time()
    scores = cross_val_score(model, X, y, cv=CV, scoring="f1", n_jobs=-1)
    return {"owner": owner, "model": name, "clean": CLEAN_VERSION,
            "f1_mean": round(float(scores.mean()), 4), "f1_std": round(float(scores.std()), 4),
            "secs": round(time.time() - t, 1)}

results = []    # every evaluate() row goes here -> copy into P3's shared results log

def logreg_ref():
    return make_pipeline(make_preprocessor(scale=True),
                         LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED))

def hgb_ref(seed=SEED):
    return make_pipeline(make_preprocessor(scale=False),
                         HistGradientBoostingClassifier(class_weight="balanced", random_state=seed))


# =====================================================================================================
# Below: not in NB1. The 80/20 protocol of work_P3_aircraft section 3, written once for every family.
# =====================================================================================================
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, roc_auc_score, confusion_matrix


def check_v1():
    """NB1 1.7: on the same v1, the two reference models give 0.4990 and 0.5081 (evaluate(), all of learn)."""
    got = [evaluate("logreg_balanced", logreg_ref(), "check")["f1_mean"],
           evaluate("hgb_balanced", hgb_ref(), "check")["f1_mean"]]
    assert got == [0.4990, 0.5081], f"not the same v1 as NB1: {got}"
    print("same v1 as NB1: logreg 0.4990, HGB 0.5081 |", CLEAN_VERSION, "| X:", X.shape)


# ---- the 80/20 split: the same call as NB1 3.10 and work_P3_aircraft 3.2 ----
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
ROW_ID_TRAIN = learn.loc[X_train.index, "row_id"].to_numpy()
ROW_ID_TEST = learn.loc[X_test.index, "row_id"].to_numpy()

FOLD = np.empty(len(y_train), dtype=int)           # which of the 5 CV folds each training row is validated in
for _k, (_, _val) in enumerate(CV.split(X_train, y_train)):
    FOLD[_val] = _k


# ---- thresholds (Team Plan 5.5) ----
THRESHOLDS = np.arange(0.05, 0.95, 0.01)      # Team Plan 5.5


def candidate_thresholds(scores, method="predict_proba"):
    """Probabilities: the Team Plan grid 0.05-0.94. SVM distances (decision_function) are not on a 0-1 scale,
    so for them the candidates are 200 quantiles of the scores, as in work_P4_pilot D.0."""
    if method == "predict_proba":
        return THRESHOLDS
    return np.unique(np.quantile(scores, np.linspace(0.40, 0.98, 200)))


def f1_at(y_true, scores, thresholds):
    """F1 of class 1 at every threshold at once: the same numbers as f1_score(y_true, scores >= t), only faster."""
    yt = np.asarray(y_true).astype(bool)
    pred = np.asarray(scores)[:, None] >= np.asarray(thresholds)[None, :]
    tp = (pred & yt[:, None]).sum(axis=0)
    denom = pred.sum(axis=0) + yt.sum()                 # predicted fatal + really fatal = 2 tp + fp + fn
    return np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)


def default_cut(method):
    """Where predict() puts the line: probability 0.5, or distance 0 for an SVM."""
    return 0.5 if method == "predict_proba" else 0.0


def f1_best_threshold(estimator, X_val, y_val):
    """Scorer for GridSearchCV: the F1 of the validation fold at its own best threshold (0.05-0.94).
    Optimistic (the threshold is chosen on the rows it scores), but equally so for every combination,
    so it ranks the combinations the way they will be used: with a tuned threshold."""
    proba = estimator.predict_proba(X_val)[:, 1]
    return float(f1_at(y_val, proba, THRESHOLDS).max())


# ---- out-of-fold scores on the 80% and the threshold (work_P3_aircraft 3.7) ----
OOF = {}          # model name -> out-of-fold scores on the 80%


def oof_scores(model, method="predict_proba"):
    """Out-of-fold score for every row of the 80% (Team Plan 5.5): each row scored by a model that never saw it."""
    s = cross_val_predict(model, X_train, y_train, cv=CV, method=method, n_jobs=-1)
    return s[:, 1] if s.ndim == 2 else s


def threshold_tuning(name, model, method="predict_proba"):
    """work_P3_aircraft 3.7 on the 80%, for any model: out-of-fold scores, then the threshold with the best F1.
    Two extra columns: the AUC, and the F1 when each fold's threshold is chosen on the OTHER four folds only
    (so the threshold never sees the rows it is scored on: an honest version of the tuned F1)."""
    t = time.time()
    s = oof_scores(model, method)
    OOF[name] = s
    cands = candidate_thresholds(s, method)
    f1s = f1_at(y_train, s, cands)
    best = int(np.argmax(f1s))
    best_t = round(float(cands[best]), 2) if method == "predict_proba" else float(cands[best])
    folds = [f1_score(y_train.iloc[FOLD == k], s[FOLD == k] >= best_t) for k in range(5)]
    honest = []
    for k in range(5):
        other = FOLD != k
        c = candidate_thresholds(s[other], method)
        t_k = c[int(np.argmax(f1_at(y_train[other], s[other], c)))]
        honest.append(f1_score(y_train.iloc[FOLD == k], s[FOLD == k] >= t_k))
    return {"model": name, "threshold": best_t,
            "F1 at default (pooled)": f1_score(y_train, s >= default_cut(method)),
            "F1 at threshold (pooled)": float(f1s[best]),
            "F1 at threshold (mean of folds)": np.mean(folds), "std of folds": np.std(folds),
            "F1, threshold from other folds": np.mean(honest), "AUC": roc_auc_score(y_train, s),
            "secs": round(time.time() - t, 1), "_folds": folds, "_honest": honest}


# ---- the test set, scored once (work_P3_aircraft 3.8) ----
def test_scores(name, model, threshold, method="predict_proba"):
    """Fit on the 80%, score the 20% test set once at `threshold`."""
    model.fit(X_train, y_train)
    s = model.predict_proba(X_test)[:, 1] if method == "predict_proba" else model.decision_function(X_test)
    pred = (s >= threshold).astype(int)
    return {"model": name, "threshold": threshold, "F1": f1_score(y_test, pred),
            "precision": precision_score(y_test, pred, zero_division=0), "recall": recall_score(y_test, pred),
            "AUC": roc_auc_score(y_test, s), "predicted fatal": int(pred.sum()), "really fatal": int(y_test.sum())}, s


def final_scores(name, model, owner, params, method="predict_proba", notes=""):
    """The whole protocol for one chosen model: threshold on the 80% (out-of-fold), then the test set once.
    Saves both sets of scores in scores/ for compare_all.ipynb and the ensembles, and returns one summary row."""
    thr = threshold_tuning(name, model, method)
    test, s_test = test_scores(name, model, thr["threshold"], method)
    row = {"model": name, "owner": owner, "method": method, "threshold": thr["threshold"],
           "cv_f1_default": thr["F1 at default (pooled)"], "cv_f1_thr": thr["F1 at threshold (pooled)"],
           "cv_f1_thr_folds_mean": thr["F1 at threshold (mean of folds)"], "cv_f1_thr_folds_std": thr["std of folds"],
           "cv_f1_honest": thr["F1, threshold from other folds"], "cv_auc": thr["AUC"],
           "test_f1": test["F1"], "test_precision": test["precision"], "test_recall": test["recall"],
           "test_auc": test["AUC"], "test_predicted_fatal": test["predicted fatal"],
           "cv_secs": thr["secs"], "params": params, "notes": notes,
           "cv_folds": thr["_folds"], "cv_honest_folds": thr["_honest"]}
    SCORES.mkdir(exist_ok=True)
    pd.concat([pd.DataFrame({"row_id": ROW_ID_TRAIN, "part": "train80", "fold": FOLD, "fatal": y_train.to_numpy(),
                             "score": OOF[name]}),
               pd.DataFrame({"row_id": ROW_ID_TEST, "part": "test20", "fold": -1, "fatal": y_test.to_numpy(),
                             "score": s_test})]).to_csv(SCORES / f"{name}.csv", index=False)
    with open(SCORES / f"{name}.json", "w", encoding="utf-8") as f:
        json.dump({k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in row.items()}, f, indent=1)
    show = {k: v for k, v in row.items() if not k.startswith("cv_folds") and not k.startswith("cv_honest_folds")}
    return pd.Series(show).to_frame(name).T


def grid_table(search, step):
    """GridSearchCV results, one row per combination, best first (by the threshold-tuned F1 when it was scored)."""
    r = search.cv_results_
    log = pd.DataFrame(r["params"]).rename(columns=lambda c: c.replace(step, ""))
    for key, col in [("f1", "f1_mean"), ("f1_thr", "f1_thr_mean")]:
        if f"mean_test_{key}" in r:
            log[col] = r[f"mean_test_{key}"]
            log[col.replace("mean", "std")] = r[f"std_test_{key}"]
            if f"mean_train_{key}" in r:
                log[col.replace("mean", "train")] = r[f"mean_train_{key}"]
    sort_by = "f1_thr_mean" if "f1_thr_mean" in log else "f1_mean"
    return log.sort_values(sort_by, ascending=False, kind="stable").round(4).reset_index(drop=True)
