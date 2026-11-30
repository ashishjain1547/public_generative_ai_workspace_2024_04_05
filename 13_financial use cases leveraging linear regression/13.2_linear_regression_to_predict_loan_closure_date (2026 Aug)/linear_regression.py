import os
import re
import sys
import subprocess
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-Qt backend, avoids Wayland plugin warning
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from sklearn.linear_model import LinearRegression

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUT_DIR = os.path.join(BASE_DIR, "out")
STATS_PATH = os.path.join(BASE_DIR, "run_stats.csv")
EXTRACTOR = os.path.join(BASE_DIR, "extract_postdate_and_balance.py")

CSV_SUFFIX = "_post_date_balance.csv"
DATE_PREFIX_RE = re.compile(r"\d{8}")
AUTO_EXTRACT = True  # regenerate the CSV when a newer statement PDF is present


def datestamp(path):
    """YYYYMMDD from the filename prefix, else the file's modification date."""
    m = DATE_PREFIX_RE.search(os.path.basename(path))
    if m:
        return m.group(0)
    return datetime.fromtimestamp(os.path.getmtime(path)).strftime("%Y%m%d")


def find_latest_csv(data_dir=DATA_DIR):
    """Return (path, YYYYMMDD) of the newest <date>_post_date_balance.csv in data_dir."""
    csv_files = [
        os.path.join(data_dir, f)
        for f in os.listdir(data_dir)
        if f.lower().endswith(CSV_SUFFIX)
    ]
    if not csv_files:
        raise FileNotFoundError(f"No *{CSV_SUFFIX} files found in {data_dir}")

    latest_csv = max(csv_files, key=lambda p: (datestamp(p), os.path.getmtime(p)))
    return latest_csv, datestamp(latest_csv)


def newest_statement_date():
    """YYYYMMDD of the newest account statement PDF, or None when it cannot be determined."""
    if not os.path.exists(EXTRACTOR):
        return None
    if BASE_DIR not in sys.path:
        sys.path.insert(0, BASE_DIR)
    dont_write_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True  # avoid leaving a __pycache__ beside the scripts
    try:
        import extract_postdate_and_balance as extractor
    except ImportError as exc:
        print(f"[WARN] Cannot check for newer statements ({exc}); using the latest CSV")
        return None
    finally:
        sys.dont_write_bytecode = dont_write_bytecode
    try:
        return extractor.find_latest_pdf(DATA_DIR)[1]
    except FileNotFoundError:
        return None


def run_extractor():
    """Regenerate the datestamped CSV from the newest statement; True on success."""
    print(f"Newer statement available; running {os.path.basename(EXTRACTOR)}")
    try:
        subprocess.run([sys.executable, EXTRACTOR], cwd=BASE_DIR, check=True)
        return True
    except subprocess.CalledProcessError as exc:
        print(f"[WARN] {os.path.basename(EXTRACTOR)} failed (exit {exc.returncode}); using the existing CSV")
        return False


def record_stats(stats_path, row):
    """Write this run's row, replacing any earlier row for the same statement date."""
    history = pd.read_csv(stats_path) if os.path.exists(stats_path) else pd.DataFrame(columns=list(row))
    history = history[history["Date"] != row["Date"]]
    history = pd.concat([history, pd.DataFrame([row])], ignore_index=True)
    history.to_csv(stats_path, index=False)


# ---- 1. Pick the newest statement's CSV, regenerating it if a newer PDF arrived ----
csv_path, date_prefix = find_latest_csv()

if AUTO_EXTRACT:
    statement_date = newest_statement_date()
    if statement_date and statement_date > date_prefix:
        print(f"Statement {statement_date} is newer than CSV {date_prefix}")
        if run_extractor():
            csv_path, date_prefix = find_latest_csv()

print(f"Reading CSV: {csv_path}")

# ---- 2. Load and validate data ----
df = pd.read_csv(csv_path)

missing = {"post_date", "balance"} - set(df.columns)
if missing:
    raise SystemExit(f"{csv_path} is missing column(s): {', '.join(sorted(missing))}")

df["post_date"] = pd.to_datetime(df["post_date"], format="%d/%m/%Y")
df["balance"] = df["balance"].astype(float)
df = (
    df.dropna(subset=["post_date", "balance"])
    .drop_duplicates(subset=["post_date", "balance"])
    .sort_values("post_date")
)

if df["post_date"].nunique() < 2:
    raise SystemExit(f"Need at least 2 distinct dates to fit a trend; {csv_path} has {df['post_date'].nunique()}")

# ---- 3. Convert dates to numeric (days since first date) ----
start_date = df["post_date"].min()
df["days"] = (df["post_date"] - start_date).dt.days

X = df[["days"]].values
y = df["balance"].values

# ---- 4. Fit Linear Regression ----
model = LinearRegression()
model.fit(X, y)

slope = model.coef_[0]
intercept = model.intercept_

print(f"Slope (balance change per day): {slope:.2f}")
print(f"Intercept: {intercept:.2f}")

# ---- 5. Predict regression line ----
df["predicted_balance"] = model.predict(X)

# ---- 6. Estimate loan completion (balance = 0) ----
# Solve: 0 = slope * days + intercept
if slope < 0:
    days_to_zero = -intercept / slope
    completion_date = start_date + timedelta(days=int(days_to_zero))
    completion_date_str = str(completion_date.date())
    print(f"\nEstimated Loan Completion Date: {completion_date_str}")
else:
    completion_date_str = "N/A"
    print("\nBalance is not trending down (slope >= 0) -> cannot estimate completion")

# ---- 7. Record stats in run_stats.csv (one row per statement date) ----
run_date = datetime.strptime(date_prefix, "%Y%m%d")
date_label = run_date.strftime("%Y-%b-%d").upper()  # e.g., "2026-AUG-06"

record_stats(STATS_PATH, {
    "Date": date_label,
    "Slope (balance change per day)": f"{slope:.2f}",
    "Intercept": f"{intercept:.2f}",
    "Estimated Loan Completion Date": completion_date_str,
})
print(f"Updated stats in {STATS_PATH}")

# ---- 8. Plot ----
os.makedirs(OUT_DIR, exist_ok=True)

plt.figure(figsize=(10, 5))
plt.scatter(df["post_date"], df["balance"], label="Actual Balance")
plt.plot(df["post_date"], df["predicted_balance"], linestyle="--", label="Regression Line")

plt.xlabel("Date")
plt.ylabel("Balance")
plt.title("Loan Balance Trend & Linear Regression")
plt.legend()
plt.grid()

plt.xticks(rotation=45)
plt.tight_layout()

out_path = os.path.join(OUT_DIR, f"{date_prefix}_trend_line.png")
plt.savefig(out_path)
print(f"Saved plot to {out_path}")
