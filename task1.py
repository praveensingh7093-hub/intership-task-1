import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend (works without a display)
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
import os

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 60)
print("  DATA CLEANING & VISUALIZATION PROJECT")
print("=" * 60)


# ── 1. Generate a Realistic Raw Dataset ───────────────────
np.random.seed(42)
N = 300

departments = ["Engineering", "Marketing", "Sales", "HR", "Finance"]
cities      = ["Mumbai", "Bangalore", "Delhi", "Hyderabad", "Chennai"]

raw_data = {
    "EmployeeID": range(1001, 1001 + N),
    "Name"      : [f"Employee_{i}" for i in range(N)],
    "Age"       : np.random.randint(22, 60, N).astype(float),
    "Department": np.random.choice(departments, N),
    "City"      : np.random.choice(cities, N),
    "Salary"    : np.random.normal(65_000, 18_000, N).round(2),
    "YearsExp"  : np.random.randint(0, 30, N).astype(float),
    "Performance": np.random.choice(["Excellent","Good","Average","Poor"], N,
                                    p=[0.20, 0.45, 0.25, 0.10]),
    "MonthlyBonus": np.random.exponential(3_000, N).round(2),
    "Satisfaction": np.random.randint(1, 11, N).astype(float),
}

df_raw = pd.DataFrame(raw_data)

# ── Introduce realistic "dirty" data ──────────────────────
# Missing values (~8 % each)
for col in ["Age", "Salary", "YearsExp", "MonthlyBonus", "Satisfaction"]:
    mask = np.random.choice([True, False], N, p=[0.08, 0.92])
    df_raw.loc[mask, col] = np.nan

# Duplicate rows
dup_indices = np.random.choice(df_raw.index, 15, replace=False)
df_raw = pd.concat([df_raw, df_raw.loc[dup_indices]], ignore_index=True)

# Outliers
df_raw.loc[np.random.choice(df_raw.index, 8, replace=False), "Salary"]      = np.random.choice([200_000, -5_000, 500_000], 8)
df_raw.loc[np.random.choice(df_raw.index, 5, replace=False), "MonthlyBonus"] = np.random.choice([50_000,  -2_000], 5)

# Inconsistent text casing
df_raw["Department"] = df_raw["Department"].apply(
    lambda x: x.lower() if np.random.rand() > 0.6 else x
)

print(f"\n[RAW DATASET]  Rows: {len(df_raw):,}  |  Columns: {df_raw.shape[1]}")
print(f"Missing values:\n{df_raw.isnull().sum()[df_raw.isnull().sum() > 0]}")
print(f"\nDuplicates   : {df_raw.duplicated().sum()}")


# ── 2. Data Cleaning ──────────────────────────────────────
print("\n" + "─" * 60)
print("  STEP 2 – CLEANING")
print("─" * 60)

df = df_raw.copy()

# 2a. Fix text casing
df["Department"] = df["Department"].str.strip().str.title()
df["City"]       = df["City"].str.strip().str.title()
df["Performance"]= df["Performance"].str.strip().str.title()
print("[✔] Standardised text casing.")

# 2b. Drop exact duplicates
before = len(df)
df = df.drop_duplicates()
print(f"[✔] Removed {before - len(df)} duplicate rows  →  {len(df):,} rows remain.")

# 2c. Remove outliers using IQR for numeric columns
def remove_outliers_iqr(dataframe, column, factor=3.0):
    Q1 = dataframe[column].quantile(0.25)
    Q3 = dataframe[column].quantile(0.75)
    IQR = Q3 - Q1
    lo, hi = Q1 - factor * IQR, Q3 + factor * IQR
    before_n = len(dataframe)
    dataframe = dataframe[(dataframe[column].isna()) |
                          ((dataframe[column] >= lo) & (dataframe[column] <= hi))]
    print(f"    {column}: removed {before_n - len(dataframe)} extreme outlier(s).")
    return dataframe

for col in ["Salary", "MonthlyBonus"]:
    df = remove_outliers_iqr(df, col)
print("[✔] Outlier removal complete.")

# 2d. Impute missing values
df["Age"]         = df["Age"].fillna(df["Age"].median())
df["Salary"]      = df.groupby("Department")["Salary"].transform(
                       lambda x: x.fillna(x.median()))
df["YearsExp"]    = df["YearsExp"].fillna(df["YearsExp"].median())
df["MonthlyBonus"]= df["MonthlyBonus"].fillna(df["MonthlyBonus"].mean())
df["Satisfaction"]= df["Satisfaction"].fillna(df["Satisfaction"].mode()[0])
print("[✔] Missing values imputed.")

# 2e. Cast types
df["Age"]          = df["Age"].astype(int)
df["YearsExp"]     = df["YearsExp"].astype(int)
df["Satisfaction"] = df["Satisfaction"].astype(int)

# 2f. Reset index
df = df.reset_index(drop=True)

print(f"\n[CLEAN DATASET]  Rows: {len(df):,}  |  Columns: {df.shape[1]}")
print(f"Remaining missing values: {df.isnull().sum().sum()}")


# ── 3. Feature Engineering ────────────────────────────────
df["TotalComp"]      = (df["Salary"] + df["MonthlyBonus"] * 12).round(2)
df["SeniorityBand"]  = pd.cut(df["YearsExp"], bins=[-1, 2, 7, 15, 100],
                               labels=["Junior","Mid","Senior","Principal"])
df["SalaryBand"]     = pd.cut(df["Salary"],
                               bins=[0, 40_000, 60_000, 80_000, 200_000],
                               labels=["<40k","40-60k","60-80k","80k+"])
print("\n[✔] Feature engineering done (TotalComp, SeniorityBand, SalaryBand).")


# ── 4. EDA Summary ───────────────────────────────────────
print("\n" + "─" * 60)
print("  STEP 4 – EXPLORATORY DATA ANALYSIS")
print("─" * 60)
print("\nDescriptive statistics (numeric):")
print(df[["Age","Salary","YearsExp","MonthlyBonus","Satisfaction","TotalComp"]].describe().round(1).to_string())


# ── 5. Visualisations ─────────────────────────────────────
PALETTE = sns.color_palette("Set2", 8)

# ── Figure 1: Overview Dashboard (2×3 grid) ───────────────
fig = plt.figure(figsize=(18, 14))
fig.suptitle("Employee Dataset — Data Cleaning & EDA Dashboard",
             fontsize=18, fontweight="bold", y=0.98)
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

# A – Salary distribution
ax1 = fig.add_subplot(gs[0, 0])
sns.histplot(df["Salary"], bins=30, kde=True, ax=ax1, color=PALETTE[0])
ax1.axvline(df["Salary"].mean(), color="crimson", linestyle="--", linewidth=1.5,
            label=f"Mean: ₹{df['Salary'].mean():,.0f}")
ax1.legend(fontsize=9)
ax1.set_title("Salary Distribution")
ax1.set_xlabel("Annual Salary (₹)")
ax1.set_ylabel("Count")

# B – Dept salary box-plot
ax2 = fig.add_subplot(gs[0, 1])
dept_order = df.groupby("Department")["Salary"].median().sort_values(ascending=False).index
sns.boxplot(data=df, x="Salary", y="Department", order=dept_order, ax=ax2, palette="Set2")
ax2.set_title("Salary by Department")
ax2.set_xlabel("Annual Salary (₹)")
ax2.set_ylabel("")

# C – Headcount by department
ax3 = fig.add_subplot(gs[0, 2])
dept_counts = df["Department"].value_counts()
bars = ax3.barh(dept_counts.index, dept_counts.values,
                color=sns.color_palette("Set2", len(dept_counts)))
for bar, v in zip(bars, dept_counts.values):
    ax3.text(v + 1, bar.get_y() + bar.get_height() / 2,
             str(v), va="center", fontsize=9)
ax3.set_title("Headcount by Department")
ax3.set_xlabel("Number of Employees")

# D – Performance distribution (pie)
ax4 = fig.add_subplot(gs[1, 0])
perf_counts = df["Performance"].value_counts()
colors_pie   = sns.color_palette("pastel", len(perf_counts))
ax4.pie(perf_counts, labels=perf_counts.index, autopct="%1.1f%%",
        colors=colors_pie, startangle=140, wedgeprops=dict(edgecolor="white", linewidth=1.5))
ax4.set_title("Performance Distribution")

# E – Years Exp vs Salary (scatter)
ax5 = fig.add_subplot(gs[1, 1])
scatter_palette = {"Excellent":"#2ecc71","Good":"#3498db",
                   "Average":"#f39c12","Poor":"#e74c3c"}
for perf, grp in df.groupby("Performance"):
    ax5.scatter(grp["YearsExp"], grp["Salary"],
                alpha=0.55, s=30, label=perf, color=scatter_palette[perf])
ax5.set_title("Experience vs Salary")
ax5.set_xlabel("Years of Experience")
ax5.set_ylabel("Annual Salary (₹)")
ax5.legend(fontsize=8, title="Performance")

# F – Avg satisfaction by seniority
ax6 = fig.add_subplot(gs[1, 2])
sat_by_seniority = df.groupby("SeniorityBand", observed=True)["Satisfaction"].mean().reset_index()
bars2 = ax6.bar(sat_by_seniority["SeniorityBand"].astype(str),
                sat_by_seniority["Satisfaction"],
                color=sns.color_palette("coolwarm", len(sat_by_seniority)))
for bar, v in zip(bars2, sat_by_seniority["Satisfaction"]):
    ax6.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
             f"{v:.1f}", ha="center", fontsize=9)
ax6.set_ylim(0, 11)
ax6.set_title("Avg Satisfaction by Seniority")
ax6.set_xlabel("Seniority Band")
ax6.set_ylabel("Avg Satisfaction (1-10)")

out1 = os.path.join(OUTPUT_DIR, "dashboard_overview.png")
fig.savefig(out1, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"\n[✔] Saved → {out1}")


# ── Figure 2: Correlation & Heatmaps ──────────────────────
fig2, axes = plt.subplots(1, 2, figsize=(16, 6))
fig2.suptitle("Correlation Analysis", fontsize=15, fontweight="bold")

numeric_cols = ["Age", "Salary", "YearsExp", "MonthlyBonus", "Satisfaction", "TotalComp"]
corr_matrix  = df[numeric_cols].corr()

sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm",
            ax=axes[0], linewidths=0.5, vmin=-1, vmax=1,
            cbar_kws={"shrink": 0.8})
axes[0].set_title("Pearson Correlation Matrix")

# Average salary by city & dept (pivot heatmap)
pivot = df.pivot_table(values="Salary", index="City", columns="Department", aggfunc="mean")
sns.heatmap(pivot, annot=True, fmt=".0f", cmap="YlOrRd",
            ax=axes[1], linewidths=0.5,
            cbar_kws={"shrink": 0.8, "label": "Avg Salary (₹)"})
axes[1].set_title("Avg Salary: City × Department")
axes[1].set_xlabel("")
axes[1].set_ylabel("")

plt.tight_layout()
out2 = os.path.join(OUTPUT_DIR, "correlation_heatmaps.png")
fig2.savefig(out2, dpi=150, bbox_inches="tight")
plt.close(fig2)
print(f"[✔] Saved → {out2}")


# ── Figure 3: Before / After Cleaning comparison ──────────
fig3, axes3 = plt.subplots(1, 2, figsize=(14, 5))
fig3.suptitle("Before vs After Cleaning — Salary Distribution", fontsize=14, fontweight="bold")

raw_salary = df_raw["Salary"].dropna()
clean_salary = df["Salary"]

axes3[0].hist(raw_salary, bins=50, color="#e74c3c", edgecolor="white", alpha=0.8)
axes3[0].set_title(f"RAW  (n={len(raw_salary):,}, range: {raw_salary.min():,.0f}–{raw_salary.max():,.0f})")
axes3[0].set_xlabel("Salary (₹)")
axes3[0].set_ylabel("Count")

axes3[1].hist(clean_salary, bins=30, color="#2ecc71", edgecolor="white", alpha=0.8)
axes3[1].set_title(f"CLEAN  (n={len(clean_salary):,}, range: {clean_salary.min():,.0f}–{clean_salary.max():,.0f})")
axes3[1].set_xlabel("Salary (₹)")

plt.tight_layout()
out3 = os.path.join(OUTPUT_DIR, "before_after_cleaning.png")
fig3.savefig(out3, dpi=150, bbox_inches="tight")
plt.close(fig3)
print(f"[✔] Saved → {out3}")


# ── 6. Export Clean Dataset ───────────────────────────────
csv_path = os.path.join(OUTPUT_DIR, "clean_employee_data.csv")
df.to_csv(csv_path, index=False)
print(f"[✔] Clean dataset saved → {csv_path}")


# ── 7. Summary Report ─────────────────────────────────────
print("\n" + "=" * 60)
print("  FINAL SUMMARY")
print("=" * 60)
print(f"  Raw rows            : {len(df_raw):,}")
print(f"  Clean rows          : {len(df):,}")
print(f"  Duplicates removed  : {df_raw.duplicated().sum()}")
print(f"  Outliers removed    : {len(df_raw) - df_raw.duplicated().sum() - len(df)}")
print(f"  Features engineered : TotalComp, SeniorityBand, SalaryBand")
print(f"\n  Key Insights")
print(f"  ─────────────────────────────────────────────────────")
print(f"  Avg Salary          : ₹{df['Salary'].mean():>10,.2f}")
print(f"  Avg Total Comp      : ₹{df['TotalComp'].mean():>10,.2f}")
print(f"  Avg Experience      : {df['YearsExp'].mean():.1f} years")
print(f"  Avg Satisfaction    : {df['Satisfaction'].mean():.1f} / 10")
top_dept = df.groupby("Department")["Salary"].mean().idxmax()
print(f"  Highest Paid Dept   : {top_dept}")
top_city = df.groupby("City")["Salary"].mean().idxmax()
print(f"  Highest Paying City : {top_city}")
print(f"\n  Output files")
print(f"  ─────────────────────────────────────────────────────")
for f in [out1, out2, out3, csv_path]:
    print(f"  ✔ {f}")
print("=" * 60)
print("  Project complete!")
print("=" * 60)
