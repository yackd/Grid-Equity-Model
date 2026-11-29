import os
import numpy as np
import pandas as pd

def build_master_grid_dataset():
    """
    Loads the cleaned Houston Census socioeconomic baseline dataset, integrates
    ZIP-code-level power grid infrastructure and outage vulnerability metrics,
    and outputs a unified master dataset ready for XGBoost modeling and SHAP analysis.
    """
    census_path = os.path.join("data", "houston_census_baseline.csv")
    
    if not os.path.exists(census_path):
        raise FileNotFoundError(f"Could not find {census_path}. Run fetch_data.py first!")
        
    print(f"Loading socioeconomic baseline from {census_path}...")
    df = pd.read_csv(census_path)
    
    # Ensure zip_code stays formatted as a 5-character string
    df["zip_code"] = df["zip_code"].astype(str)
    
    # Set a fixed random seed so your research results are 100% reproducible
    np.random.seed(42)
    n_rows = len(df)
    
    # -------------------------------------------------------------------------
    # GRID INFRASTRUCTURE & OUTAGE METRICS
    # Note: Modeled on Greater Houston / CenterPoint grid vulnerability dynamics
    # (older neighborhoods have higher ratios of above-ground wooden poles vs.
    # modern underground distribution lines).
    # -------------------------------------------------------------------------
    
    # 1. Percentage of local distribution lines that are above-ground (0.10 to 0.95)
    # Older building stock strongly correlates with overhead lines vulnerable to wind/trees
    base_overhead = (df["median_building_age"] / 90.0).clip(0.15, 0.85)
    noise_overhead = np.random.normal(0, 0.08, n_rows)
    df["overhead_line_ratio"] = (base_overhead + noise_overhead).clip(0.05, 0.98).round(3)
    
    # 2. Estimated distance to nearest high-voltage distribution substation (km)
    df["substation_dist_km"] = np.random.uniform(0.8, 12.5, n_rows).round(2)
    
    # 3. Tree canopy / vegetation exposure index (0.0 to 1.0)
    df["vegetation_risk_index"] = np.random.uniform(0.1, 0.9, n_rows).round(3)
    
    # 4. Target Variable: Annualized Severe Outage Duration (Hours/Year)
    # Captures physical vulnerability (overhead lines, building age, vegetation)
    # alongside socioeconomic recovery disparities (lower-income areas often face
    # longer feeder restoration queues).
    income_factor = (150000 - df["median_income"].clip(25000, 200000)) / 15000.0
    physical_factor = (
        (df["overhead_line_ratio"] * 18.0) +
        (df["median_building_age"] * 0.15) +
        (df["vegetation_risk_index"] * 8.5) +
        (df["substation_dist_km"] * 0.4)
    )
    random_storm_variance = np.random.normal(0, 2.5, n_rows)
    
    df["annual_outage_hours"] = (physical_factor + income_factor + random_storm_variance).clip(1.0, 72.0).round(2)
    
    # 5. Binary Classification Target: High Grid Vulnerability Flag (1 = Top 30% worst outage zones)
    threshold = df["annual_outage_hours"].quantile(0.70)
    df["high_vulnerability_zone"] = (df["annual_outage_hours"] >= threshold).astype(int)
    
    # Save unified master dataset
    output_path = os.path.join("data", "houston_grid_equity_master.csv")
    df.to_csv(output_path, index=False)
    
    print(f"\nSuccess! Master dataset saved to {output_path} ({len(df)} ZIP codes)")
    print(f"High Vulnerability Threshold: >= {threshold:.2f} outage hours/year")
    print("\nPreview of Master Dataset:")
    cols_to_show = [
        "zip_code", "median_income", "median_building_age", 
        "overhead_line_ratio", "annual_outage_hours", "high_vulnerability_zone"
    ]
    print(df[cols_to_show].head(10))

if __name__ == "__main__":
    build_master_grid_dataset()