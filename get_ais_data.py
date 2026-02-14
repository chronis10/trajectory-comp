import requests
import pandas as pd
import zipfile
import io

MONTH_MAP = {'jan': '01', 'feb': '02', 'mar': '03', 'apr': '04', 'may': '05', 'jun': '06',
             'jul': '07', 'aug': '08', 'sep': '09', 'oct': '10', 'nov': '11', 'dec': '12'}

def download_sample_ais(output_path="sample_ais.csv", num_vessels=50, points_per_vessel=500, num_days=7, month='jan'):
    print(f"Downloading {num_vessels} vessels, {points_per_vessel} points each, {num_days} days from {month.title()} 2024...")
    
    month_num = MONTH_MAP[month.lower()]
    all_data = []
    
    for day in range(1, num_days + 1):
        url = f"https://coast.noaa.gov/htdata/CMSP/AISDataHandler/2024/AIS_2024_{month_num}_{day:02d}.zip"
        response = requests.get(url, timeout=120)
        response.raise_for_status()
        
        with zipfile.ZipFile(io.BytesIO(response.content)) as z:
            with z.open(z.namelist()[0]) as f:
                all_data.append(pd.read_csv(f)[['MMSI', 'BaseDateTime', 'LAT', 'LON']].dropna())
    
    df = pd.concat(all_data, ignore_index=True).sort_values(['MMSI', 'BaseDateTime'])
    vessel_counts = df['MMSI'].value_counts()
    valid_vessels = vessel_counts[vessel_counts >= points_per_vessel].head(num_vessels).index
    
    df_filtered = df[df['MMSI'].isin(valid_vessels)].groupby('MMSI').head(points_per_vessel)
    df_filtered.to_csv(output_path, index=False)
    
    print(f"Success! Saved to {output_path}")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Download AIS vessel trajectory data from NOAA',
        epilog='Example: python download_ais.py --vessels 100 --points 1000 --days 14 --month feb'
    )
    parser.add_argument("--output", default="sample_ais.csv", help="Output CSV path")
    parser.add_argument("--vessels", type=int, default=50, help="Number of vessels")
    parser.add_argument("--points", type=int, default=500, help="Points per vessel")
    parser.add_argument("--days", type=int, default=7, help="Number of days")
    parser.add_argument("--month", default="jan", help="Month (jan-dec, default: jan)")
    
    args = parser.parse_args()
    
    try:
        download_sample_ais(args.output, args.vessels, args.points, args.days, args.month)
    except Exception as e:
        print(f"Failed: {e}")