import os
import requests
import pandas as pd

def fetch_texas_census_data():
    """
    Fetches ZIP Code Tabulation Area (ZCTA) socioeconomic and housing metrics
    from the US Census ACS 5-Year API, filters locally to the Greater Houston area,
    engineers building age, and saves a clean baseline CSV for machine learning.
    """
    # Connect to Census ACS 5-Year API endpoint for ZCTA data
    url = "https://api.census.gov/data/2022/acs/acs5"
    
    # Official Census Variable Codes:
    # B19013_001E: Median Household Income
    # B25077_001E: Median Home Value
    # B25035_001E: Median Year Structure Built
    # B01003_001E: Total Population
    variables = "NAME,B19013_001E,B25077_001E,B25035_001E,B01003_001E"
    
    # Request all ZIP codes nationally with your authenticated API key
    params = {
        "get": variables,
        "for": "zip code tabulation area:*",
        "key": "YOUR_CENSUS_API_KEY_HERE"  # Replace with your actual Census API key
    }
    
    # Custom user-agent header to ensure requests go through cleanly
    headers = {
        "User-Agent": "GridEquityModel/1.0 (student-research-project)"
    }
    
    print("Requesting national ZIP-code socioeconomic data from U.S. Census API...")
    response = requests.get(url, params=params, headers=headers)
    
    print(f"Response Status Code: {response.status_code}")
    
    # Verify the response is successful and contains valid text data
    if response.status_code != 200 or not response.text.strip():
        raise Exception(f"API Error (Status {response.status_code}): {response.text}")
        
    # Convert raw JSON response into a Pandas DataFrame (row 0 contains headers)
    data = response.json()
    df = pd.DataFrame(data[1:], columns=data[0])
    
    # Rename technical Census column codes to human-readable names
    df = df.rename(columns={
        "zip code tabulation area": "zip_code",
        "B19013_001E": "median_income",
        "B25077_001E": "median_home_value",
        "B25035_001E": "median_year_built",
        "B01003_001E": "total_population"
    })
    
    # Convert metric columns from strings to numbers, replacing Census error codes (<0) with None
    numeric_cols = ["median_income", "median_home_value", "median_year_built", "total_population"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df.loc[df[col] < 0, col] = None
        
    # Filter locally to Greater Houston / Harris County ZIP codes (770xx through 775xx)
    houston_df = df[df["zip_code"].str.startswith(("770", "772", "773", "774", "775"))].copy()
    
    # Feature Engineering: Calculate building age using 2026 as the baseline
    houston_df["median_building_age"] = 2026 - houston_df["median_year_built"]
    
    # Drop rows missing essential core financial or structural data
    houston_df = houston_df.dropna(subset=["median_income", "median_home_value", "median_year_built"])
    
    # Ensure the target directory exists and save the clean dataset as a CSV
    os.makedirs("data", exist_ok=True)
    output_path = os.path.join("data", "houston_census_baseline.csv")
    houston_df.to_csv(output_path, index=False)
    
    print(f"Success! Saved {len(houston_df)} clean Houston-area ZIP codes to {output_path}")
    print("\nPreview of your data:")
    print(houston_df[["zip_code", "median_income", "median_home_value", "median_building_age", "total_population"]].head(10))

if __name__ == "__main__":
    fetch_texas_census_data()