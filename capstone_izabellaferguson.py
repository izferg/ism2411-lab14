"""
ISM2411 Capstone — Marketing Campaign Analysis
Izabella Ferguson
December 1st 2026

Business Questions:
  1. Which marketing channel generates the most revenue, and how does each channel's revenue share compare to its share of ad spend and overall ROAS?
  2. Is there a seasonal pattern in monthly marketing revenue, and which months outperform the annual monthly average?
  3. How do campaign types differ in Return on Ad Spend (ROAS) and Cost Per Acquisition (CPA)?
  4. Are negative-revenue campaigns (returns/chargebacks) concentrated in a specific campaign type?

AI Disclosure: Used AI assistance to structure matplotlib formatting and validate summary statistics.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Ensure output directories exist on a fresh repo download
os.makedirs("charts", exist_ok=True)
os.makedirs("data", exist_ok=True)

#  1. LOAD 
DATA_FILE = "data/capstone_marketing.csv"
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print("\nMissing values (raw):")
print(df.isnull().sum())

#  2. CLEAN 
# Standardize column names to snake_case for consistent referencing
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Parse date using format='mixed' to rescue valid dates written as MM/DD/YYYY or 'Month DD YYYY',
# while coercing invalid placeholders ('TBD', 'pending', '00/00/0000', '2025-13-01') to NaT
df["date"] = pd.to_datetime(df["date"], format="mixed", errors="coerce")

# Drop rows with missing or unparseable dates
# Reason: Cannot analyze monthly/quarterly seasonality without a valid campaign date
df = df.dropna(subset=["date"])

# Strip "$" and "," from spend and revenue and cast to float for financial math
df["spend"] = df["spend"].str.replace("$", "", regex=False).str.replace(",", "", regex=False).astype(float)
df["revenue"] = df["revenue"].str.replace("$", "", regex=False).str.replace(",", "", regex=False).astype(float)

# Clean channel text: strip whitespace, standardize to Title Case, and fix spelling typos
df["channel"] = df["channel"].str.strip().str.title()
df["channel"] = df["channel"].replace({
    "Paid Serch": "Paid Search",
    "Socail Media": "Social Media"
})

# Fill missing region values with "Unknown"
# Reason: Preserves valid spend and revenue records for channel and seasonal totals
df["region"] = df["region"].fillna("Unknown")

# Remove placeholder conversion value of 9999 revealed by describe()
# Reason: 9999 conversions on small click counts is a data-entry placeholder, not real performance
df = df[df["conversions"] != 9999]

# Impute missing conversions with the median (50.0)
# Reason: Preserves rows with valid spend/revenue while avoiding skew from high-volume outliers
df["conversions"] = df["conversions"].fillna(df["conversions"].median())

# Remove exact duplicate rows
# Reason: Prevents double-counting campaign spend and revenue
df = df.drop_duplicates()

# Save a snapshot of all valid rows (including negative revenue) before filtering for forward sales
df_all_valid = df.copy()

# Exclude negative revenue rows (refunds/chargebacks) for forward revenue performance analysis
# Reason: Primary ROI analysis measures positive sales generation; negative campaigns are analyzed in Q4
df = df[df["revenue"] >= 0].copy()
print("\nClean shape:", df.shape)

#  3. DERIVED COLUMNS 
df["roas"] = df["revenue"] / df["spend"]
df["cpa"] = np.where(df["conversions"] > 0, df["spend"] / df["conversions"], np.nan)
df["ctr"] = (df["clicks"] / df["impressions"]) * 100
df["month"] = df["date"].dt.month
df["quarter"] = df["date"].dt.quarter

# ── 4. DESCRIPTIVE SUMMARY 
print("\nDescriptive stats (clean):")
print(df.describe().round(2))
print("\nRevenue by region:")
print(df.groupby("region")["revenue"].sum().sort_values(ascending=False).round(2))

# Set consistent visual style
sns.set_theme(style="whitegrid")

# ── 5. BUSINESS QUESTION 1 
# Question 1: Which marketing channel generates the most revenue, and how does each channel's
# revenue share compare to its share of ad spend and overall ROAS?
q1 = df.groupby("channel").agg(
    total_spend=("spend", "sum"),
    total_revenue=("revenue", "sum")
).sort_values("total_revenue", ascending=False)
q1["overall_roas"] = q1["total_revenue"] / q1["total_spend"]
q1["spend_share_pct"] = (q1["total_spend"] / q1["total_spend"].sum()) * 100
q1["rev_share_pct"] = (q1["total_revenue"] / q1["total_revenue"].sum()) * 100
print("\n--- Q1: Channel Revenue, Spend Share & ROAS ---")
print(q1.round(2))

fig, ax = plt.subplots(figsize=(10, 5.5))
x = np.arange(len(q1))
width = 0.36
ax.bar(x - width / 2, q1["spend_share_pct"], width, label="Share of Total Spend (%)", color="#94a3b8")
ax.bar(x + width / 2, q1["rev_share_pct"], width, label="Share of Total Revenue (%)", color="#2563eb")
ax.set_xticks(x)
ax.set_xticklabels(q1.index)
plt.title("Marketing Spend Share vs. Revenue Share by Channel (2025)", fontsize=13, fontweight="bold")
plt.xlabel("Marketing Channel")
plt.ylabel("Percentage of Total (%)")
plt.legend()
plt.tight_layout()
plt.savefig("charts/q1_channel_spend_vs_revenue.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: Paid Search drove $12.34M (36.9% of revenue) on just 12.7% of spend (4.28x ROAS), whereas Television consumed 53.9% of spend ($12.23M) for only 20.4% of revenue (0.56x ROAS).

# 6. BUSINESS QUESTION 2 
# Question 2: Is there a seasonal pattern in monthly marketing revenue, and which months
# outperform the annual monthly average?
q2 = df.groupby("month").agg(
    total_revenue=("revenue", "sum"),
    total_spend=("spend", "sum")
)
avg_monthly_rev = q2["total_revenue"].mean()
q2["pct_vs_avg"] = ((q2["total_revenue"] - avg_monthly_rev) / avg_monthly_rev) * 100
print(f"\n--- Q2: Monthly Seasonality (Annual Monthly Avg = ${avg_monthly_rev:,.2f}) ---")
print(q2.round(2))

month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
plt.figure(figsize=(10, 5))
plt.plot(q2.index, q2["total_revenue"] / 1e6, marker="o", linewidth=2.5, color="#0f766e", label="Monthly Revenue")
plt.axhline(avg_monthly_rev / 1e6, color="#dc2626", linestyle="--", linewidth=1.5,
            label=f"Monthly Average (${avg_monthly_rev / 1e6:.2f}M)")
plt.xticks(range(1, 13), month_labels)
plt.title("Monthly Marketing Revenue vs. Annual Monthly Average (2025)", fontsize=13, fontweight="bold")
plt.xlabel("Month (2025)")
plt.ylabel("Total Revenue ($ Millions)")
plt.legend()
plt.tight_layout()
plt.savefig("charts/q2_monthly_seasonality.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: Revenue surged in Q4 holiday months, with November ($5.15M, +84.9% above average) and December ($5.05M, +81.1% above average) outperforming the $2.79M monthly baseline.

# 7. BUSINESS QUESTION 3 
# Question 3: How do campaign types differ in Return on Ad Spend (ROAS) and Cost Per Acquisition (CPA)?
q3 = df.groupby("campaign_type").agg(
    total_spend=("spend", "sum"),
    total_revenue=("revenue", "sum"),
    total_conversions=("conversions", "sum")
)
q3["overall_roas"] = q3["total_revenue"] / q3["total_spend"]
q3["cpa"] = q3["total_spend"] / q3["total_conversions"]
q3 = q3.sort_values("overall_roas", ascending=False)
print("\n--- Q3: Campaign Type ROAS & CPA ---")
print(q3.round(2))

fig, ax1 = plt.subplots(figsize=(9, 5))
bars = ax1.bar(q3.index, q3["overall_roas"], color=["#16a34a", "#2563eb", "#f59e0b", "#dc2626"], width=0.55)
plt.title("Overall Return on Ad Spend (ROAS) by Campaign Type", fontsize=13, fontweight="bold")
plt.xlabel("Campaign Type")
plt.ylabel("Overall ROAS (Revenue / Spend)")
for bar in bars:
    h = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.05, f"{h:.2f}x", ha="center", fontweight="bold")
plt.ylim(0, q3["overall_roas"].max() + 0.4)
plt.tight_layout()
plt.savefig("charts/q3_campaign_type_roas.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: Retargeting achieved the highest efficiency at 2.36x ROAS and $38.98 CPA, while Awareness lost money at 0.64x ROAS and $138.92 CPA.

#  8. BUSINESS QUESTION 4 
# Question 4: Are negative-revenue campaigns (returns/chargebacks) concentrated in a specific campaign type?
neg_by_type = df_all_valid[df_all_valid["revenue"] < 0]["campaign_type"].value_counts()
tot_by_type = df_all_valid["campaign_type"].value_counts()
q4 = pd.DataFrame({
    "negative_campaigns": neg_by_type,
    "total_campaigns": tot_by_type
})
q4["neg_rate_pct"] = (q4["negative_campaigns"] / q4["total_campaigns"]) * 100
q4 = q4.sort_values("neg_rate_pct", ascending=False)
print("\n--- Q4: Negative Revenue Rate by Campaign Type ---")
print(q4.round(2))

plt.figure(figsize=(9, 5))
bars = plt.bar(q4.index, q4["neg_rate_pct"], color="#e11d48", width=0.55)
plt.title("Share of Campaigns Resulting in Negative Revenue by Campaign Type", fontsize=13, fontweight="bold")
plt.xlabel("Campaign Type")
plt.ylabel("Negative-Revenue Campaign Rate (%)")
for bar in bars:
    h = bar.get_height()
    plt.text(bar.get_x() + bar.get_width() / 2, h + 0.15, f"{h:.2f}%", ha="center", fontweight="bold")
plt.ylim(0, q4["neg_rate_pct"].max() + 1.0)
plt.tight_layout()
plt.savefig("charts/q4_negative_revenue_rate.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: Promotion campaigns accounted for 66.4% of all negative-revenue campaigns (83 of 125) with a 5.72% loss rate—over 3x higher than any other campaign type.

#  9. SAVE CLEAN DATA 
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")


# M14
# Column names- 
# Standardized to lowercase snake_case using .str.lower().str.replace(" ", "_").
# Bad dates-
# Parsed date with pd.to_datetime(..., format="mixed", errors="coerce") to recover valid mixed formats and turn junk strings ('TBD', 'pending', '00/00/0000', '2025-13-01') into NaT, then dropped missing dates via dropna(subset=["date"]).
# Money stored as text with $-
# Stripped "$" and "," from both spend and revenue and cast both columns to float.
# Missing values-
# Filled blank region cells with "Unknown" and imputed missing conversions with the median (50.0) so valid revenue/spend rows are preserved.
# Category typos-
# Normalized channel with .str.strip().str.title() and mapped misspellings ("Paid Serch" to "Paid Search", "Socail Media" to "Social Media").
# Impossible values-
# Filtered out placeholder 9999 values in conversions (df[df["conversions"] != 9999]
# Duplicates- n
# Removed exact duplicate rows using df.drop_duplicates().
# Negative amounts- 
# Saved a snapshot (df_all_valid) to analyze negative-revenue refund/chargeback campaigns in Q4, while filtering df[df["revenue"] >= 0] for forward sales performance.