"""
ISM2411 Capstone - Shipping & Delivery Analysis
Author: Lucy Carandang
Date:   12/6/2026

Business Questions:
  1. Which carrier is late most often, and is the cheapest carrier worth it?
  2. Which warehouse ships late most, and in which months?
  3. How much freight did on-time guarantees refund, and which late
     deliveries got nothing back?

AI Disclosure: Claude (AI) used to help clarify Python language. Additionally, used to
explain pandas.
"""

import os

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Work from this script's own folder so data/ and charts/ are always found
os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("charts", exist_ok=True)

# -- 1. LOAD --------------------------------------------------------------
DATA_FILE = "data/capstone_shipments.csv"
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())

# -- 2. CLEAN -------------------------------------------------------------
# Document every decision with a comment explaining WHY.

# Standardize column names so they are easy and consistent to type
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Drop rows with a blank ship date
# Reason: a shipment cannot be placed in a month without a date
df = df.dropna(subset=["ship_date"])

# Parse ship_date. The file mixes three formats, so try each one in turn.
# Junk (TBD, unknown, 00/00/0000) and impossible dates (2025-02-30) become NaT.
raw_date = df["ship_date"].str.strip()
parsed = pd.to_datetime(raw_date, format="%Y-%m-%d", errors="coerce")
for fmt in ["%m/%d/%Y", "%B %d %Y"]:
    parsed = parsed.fillna(pd.to_datetime(raw_date, format=fmt, errors="coerce"))
df["ship_date"] = parsed
print("Unreadable dates dropped:", df["ship_date"].isna().sum())
df = df.dropna(subset=["ship_date"])

# Money is stored as text: remove "$" and "," then convert to float
for col in ["order_value", "freight_cost"]:
    df[col] = df[col].str.replace("$", "", regex=False)
    df[col] = df[col].str.replace(",", "", regex=False).astype(float)

# KEEP negative freight_cost rows
# Reason: they are refunds under an on-time guarantee, which question 3 measures

# Remove impossible values that describe() reveals
print(df.describe())
# Reason: a shipment of 0 units ships nothing, and 9999 is a typed placeholder
df = df[(df["units"] > 0) & (df["units"] != 9999)]

# Blank warehouse (text column): label it "Unknown"
# Reason: the carrier and delivery times on these rows are still valid
df["warehouse"] = df["warehouse"].fillna("Unknown")

# Blank actual_days (number column): leave blank ("not recorded")
# Reason: filling with a median would invent whether a shipment was late.
# These rows are left out of late rates only.

# Fix carrier typos: first spaces and capitals, then look at what is left
df["carrier"] = df["carrier"].str.strip().str.title()
print(df["carrier"].value_counts())
# Two errors survive: a missing letter and a double space inside the name
df["carrier"] = df["carrier"].replace(
    {"Costal Express": "Coastal Express", "Gulf  Parcel": "Gulf Parcel"}
)

# Remove exact duplicates so no shipment is counted twice
df = df.drop_duplicates()
print("Clean shape:", df.shape)

# -- 3. DERIVED COLUMNS ---------------------------------------------------
df["month"] = df["ship_date"].dt.month
df["quarter"] = df["ship_date"].dt.quarter
# late is 1 (late), 0 (on time or early) or blank (delivery days not recorded)
df["late"] = (df["actual_days"] > df["promised_days"]).astype(float)
df.loc[df["actual_days"].isna(), "late"] = float("nan")
df["refund"] = (-df["freight_cost"]).clip(lower=0)
df["freight_charged"] = df["freight_cost"].where(df["freight_cost"] >= 0)

# -- 4. DESCRIPTIVE SUMMARY -----------------------------------------------
print("\nDescriptive stats (clean):")
print(df.describe())
print("\nShipments by carrier:")
print(df["carrier"].value_counts())
print("\nOverall late rate: {:.1%}".format(df["late"].mean()))

# -- 5. BUSINESS QUESTION 1 -----------------------------------------------
# Which carrier is late most often, and is the cheapest carrier worth it?
carriers = df.groupby("carrier").agg(
    shipments=("shipment_id", "count"),
    late_rate=("late", "mean"),
    avg_freight=("freight_charged", "mean"),
    median_freight=("freight_charged", "median"),
    avg_units=("units", "mean"),
    avg_promised=("promised_days", "mean"),
).sort_values("late_rate", ascending=False)
print("\nQ1 carrier scorecard:")
print(carriers.round(3))

fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
axes[0].barh(carriers.index, carriers["late_rate"] * 100, color="#c0504d")
axes[0].set_xlabel("Late shipments (%)")
axes[0].set_ylabel("Carrier")
axes[1].barh(carriers.index, carriers["avg_freight"], color="#4472a8")
axes[1].set_xlabel("Average freight charged per shipment ($)")
axes[0].bar_label(axes[0].containers[0], fmt="%.1f%%", padding=3)
axes[1].bar_label(axes[1].containers[0], fmt="$%.2f", padding=3)
for ax in axes:
    ax.margins(x=0.2)
axes[0].invert_yaxis()
fig.suptitle("Carrier Late Rate vs. Freight Price, 2025")
plt.tight_layout()
plt.savefig("charts/q1_carrier_late_vs_cost.png", dpi=150, bbox_inches="tight")
plt.show()
# A: Gulf Parcel is cheapest ($50.40 average) but late on 38.4% of shipments,
# versus 16.4% for Swift Line Freight, which averages $15.79 more per shipment.

# -- 6. BUSINESS QUESTION 2 -----------------------------------------------
# Which warehouse ships late most, and in which months?
known = df[df["warehouse"] != "Unknown"]
by_wh = known.groupby("warehouse")["late"].mean().sort_values(ascending=False)
print("\nQ2 late rate by warehouse:")
print(by_wh.round(3))
wh_month = known.pivot_table(index="warehouse", columns="month", values="late") * 100
print(wh_month.loc[by_wh.index].round(1).to_string())
print("Shipments per cell:")
print(known.pivot_table(index="warehouse", columns="month", values="late",
                        aggfunc="count").to_string())
peak = df["month"].isin([11, 12])
print("Late rate Nov-Dec: {:.1%}, Jan-Oct: {:.1%}".format(
    df.loc[peak, "late"].mean(), df.loc[~peak, "late"].mean()))

plt.figure(figsize=(10, 3.8))
sns.heatmap(wh_month.loc[by_wh.index], annot=True, fmt=".0f", cmap="Reds",
            cbar_kws={"label": "Late shipments (%)"})
plt.title("Late Rate (%) by Warehouse and Ship Month, 2025")
plt.xlabel("Ship month (1 = January)")
plt.ylabel("Warehouse")
plt.tight_layout()
plt.savefig("charts/q2_warehouse_month_late.png", dpi=150, bbox_inches="tight")
plt.show()
# A: Dallas is late most often, and December in Dallas is the worst
# warehouse-month; November and December are high across the network.

# -- 7. BUSINESS QUESTION 3 -----------------------------------------------
# How much freight did on-time guarantees refund, and which late deliveries
# got nothing back?
late_rows = df[df["late"] == 1]
refunds = pd.DataFrame({
    "late_shipments": late_rows.groupby("carrier").size(),
    "late_refunded": late_rows[late_rows["refund"] > 0].groupby("carrier").size(),
    "refund_dollars": df.groupby("carrier")["refund"].sum(),
    "late_freight_not_refunded": late_rows.groupby("carrier")["freight_charged"].sum(),
}).fillna(0).sort_values("refund_dollars", ascending=False)
print("\nQ3 refunds and unrefunded late freight:")
print(refunds.round(2).to_string())
print("Total refunded: ${:,.2f} on {} shipments".format(
    df["refund"].sum(), (df["refund"] > 0).sum()))
print("Refunded shipments: late {}, not recorded {}, on time {}".format(
    (df.loc[df["refund"] > 0, "late"] == 1).sum(),
    df.loc[df["refund"] > 0, "late"].isna().sum(),
    (df.loc[df["refund"] > 0, "late"] == 0).sum()))
print("Freight paid on late, unrefunded shipments: ${:,.2f}".format(
    late_rows["freight_charged"].sum()))

ax = refunds[["refund_dollars", "late_freight_not_refunded"]].plot(
    kind="bar", figsize=(9, 4), color=["#4f8a5b", "#c0504d"], rot=0)
for bars in ax.containers:
    ax.bar_label(bars, fmt="${:,.0f}", padding=2, fontsize=8)
ax.legend(["Refunded under guarantee", "Paid on late shipments, not refunded"])
ax.margins(y=0.15)
plt.title("Late-Delivery Freight: Refunded vs. Not Refunded, 2025")
plt.xlabel("Carrier")
plt.ylabel("Freight ($)")
plt.tight_layout()
plt.savefig("charts/q3_refunds_by_carrier.png", dpi=150, bbox_inches="tight")
plt.show()
# A: only Swift Line and Coastal issued refunds; Gulf Parcel and
# Blue Route refunded nothing on their late shipments.

# -- 8. SAVE CLEAN DATA ---------------------------------------------------
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")
