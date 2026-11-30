"""
ISM2411 Lab 14 — Clean a Messy Sales CSV
Name: Izabella Ferguson

SELF-ASSESSMENT REFLECTION:
1. Which of the three cleaning decisions — drop, fill, or flag — feels most 
   ambiguous to you? What additional information would you want before making 
   that call on real data?
   -> Dropping rows missing essential identifiers (order_id, order_date) feels 
      the most ambiguous. Without knowing why they are missing, we risk throwing 
      away valuable revenue records. On real data, I would want to check database 
      logs or contact the sales operations team to see if these records can be 
      recovered or matched using customer IDs or shipping timestamps.

2. Look at your comments. If someone who didn't know the dataset read your 
   script, would they understand why you made each decision? Revise any comment 
   that only says what you did without saying why.
   -> Yes, each transformation block now includes reasoning (e.g., why we drop 
      9,999 placeholders as invalid test entries versus keeping negative 
      revenues as legitimate customer returns).

3. After running describe(), what is the most important thing you noticed 
   about this dataset that you did not expect when you first loaded it?
   -> The presence of negative quantities/revenues (returns) and extreme outliers 
      like 9,999 units sold highlight how messy raw business data can be. Left 
      uncleaned, these anomalies would heavily skew our financial reporting and 
      mean revenue calculations in Module 15.
"""

import pandas as pd

# ==========================================
# EXERCISE 1: INSPECT
# ==========================================
df = pd.read_csv("data/messy_sales.csv")

print("--- INITIAL INFO ---")
print(df.info())
print("\n--- INITIAL NULL COUNTS ---")
print(df.isnull().sum())

# OBSERVATIONS (Data Quality Issues):
# 1. Column names contain mixed casing and spaces (e.g., 'Unit Price', 'Quantity Sold').
# 2. 'Unit Price' is stored as a string (str) instead of float because it includes '$' and ','.
# 3. Missing values exist across several columns: Order ID (31), Order Date (25), 
#    Region (111), Quantity Sold (94), and Customer ID (362).


# ==========================================
# EXERCISE 2: STANDARDIZE COLUMN NAMES
# ==========================================
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
print("\n--- STANDARDIZED COLUMNS ---")
print(df.columns.tolist())


# ==========================================
# EXERCISE 3: HANDLE MISSING VALUES
# ==========================================
# Drop rows missing essential business identifiers (order_id, order_date) 
# because an order cannot be analyzed without a unique ID and timestamp.
print(f"\nShape before dropping missing IDs/dates: {df.shape}")
df = df.dropna(subset=["order_id", "order_date"])
print(f"Shape after dropping missing IDs/dates: {df.shape}")

# Fill numeric columns that have few missing values (quantity_sold) with the mean
# so we preserve valid sales records for aggregate reporting.
df["quantity_sold"] = df["quantity_sold"].fillna(df["quantity_sold"].mean())
print("\n--- NULL COUNTS AFTER TARGETED CLEANING ---")
print(df[["order_id", "order_date", "unit_price", "quantity_sold"]].isnull().sum())


# ==========================================
# EXERCISE 4: FIX TYPES & ADD REVENUE
# ==========================================
# Convert order_date to datetime; inconsistent date formats or junk strings become NaT.
df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")
print(f"\nNumber of NaT values created in order_date: {df['order_date'].isna().sum()}")

# Strip '$' and ',' from unit_price before converting to float.
df["unit_price"] = (
    df["unit_price"]
    .astype(str)
    .str.replace("$", "", regex=False)
    .str.replace(",", "", regex=False)
    .astype(float)
)

# Convert quantity_sold from float to integer.
df["quantity_sold"] = df["quantity_sold"].astype(int)

# Create the revenue column needed for Module 15 charts.
df["revenue"] = (df["unit_price"] * df["quantity_sold"]).round(2)

print("\n--- UPDATED DTYPES ---")
print(df.dtypes)


# ==========================================
# EXERCISE 5: CHECK DUPLICATES
# ==========================================
print(f"\nDuplicate rows found: {df.duplicated().sum()}")
df = df.drop_duplicates()
print(f"Shape after removing duplicates: {df.shape}")


# ==========================================
# EXERCISE 6: DESCRIBE & HANDLE OUTLIERS
# ==========================================
print("\n--- SUMMARY STATISTICS (.describe()) ---")
print(df.describe())

# SUSPICIOUS STATISTICS & BUSINESS EXPLANATIONS:
# 1. Negative revenue / negative unit_price: These represent customer returns or refunds 
#    where money went back to the customer. We keep these as they reflect real financial data.
# 2. Absurdly high max quantity (9,999): This is clearly a testing placeholder or data-entry 
#    error rather than a legitimate bulk purchase, so we filter it out.

# Drop rows with unrealistic placeholder quantities (quantity_sold == 9999).
df = df[df["quantity_sold"] != 9999]
print(f"Shape after dropping quantity placeholders: {df.shape}")


# ==========================================
# EXERCISE 7: SAVE CLEANED DATA
# ==========================================
df.to_csv("data/clean_sales.csv", index=False)

# Reload and verify with parse_dates to ensure order_date comes back as datetime64.
df_reloaded = pd.read_csv("data/clean_sales.csv", parse_dates=["order_date"])
print("\n--- RELOADED INFO (VERIFICATION) ---")
print(df_reloaded.info())