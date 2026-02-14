import requests
import pandas as pd
import sys
from pathlib import Path


def download_sample_ais(
        output_path="sample_ais.csv", 
        num_vessels=50, 
        points_per_vessel=500,
        num_days=7
    ):
    """
    Download AIS sample from NOAA by combining multiple days.
    
    Args:
        output_path: Where to save CSV
        num_vessels: Number of unique ships  
        points_per_vessel: Points per trajectory
    """
    print(f"Downloading AIS data from NOAA (this will take a few minutes)...")
    print(f"  Target: {num_vessels} vessels, {points_per_vessel} points each")
    
    try:
        import zipfile
        import io
        from collections import defaultdict
        
        # Download first 7 days of Jan 2024 to get enough vessels
        all_data = []
        
        for day in range(1, num_days+1):
            url = f"https://coast.noaa.gov/htdata/CMSP/AISDataHandler/2024/AIS_2024_01_{day:02d}.zip"
            print(f"  Downloading day {day}/7...")
            
            response = requests.get(url, timeout=120)
            response.raise_for_status()
            
            with zipfile.ZipFile(io.BytesIO(response.content)) as z:
                csv_name = z.namelist()[0]
                with z.open(csv_name) as f:
                    df_day = pd.read_csv(f)
                    df_day = df_day[['MMSI', 'BaseDateTime', 'LAT', 'LON']].dropna()
                    all_data.append(df_day)
            
            print(f"    Loaded {len(df_day)} rows")
        
        df = pd.concat(all_data, ignore_index=True)
        df = df.sort_values(['MMSI', 'BaseDateTime'])
        
        
        vessel_counts = df['MMSI'].value_counts()
        valid_vessels = vessel_counts[vessel_counts >= points_per_vessel].head(num_vessels).index
        if len(valid_vessels) < num_vessels:
            print(f"  Warning: Only found {len(valid_vessels)} vessels (requested {num_vessels})")
        df = df[df['MMSI'].isin(valid_vessels)]
        df = df.groupby('MMSI').head(points_per_vessel).reset_index(drop=True)
        df.to_csv(output_path, index=False)
        
        size_mb = Path(output_path).stat().st_size / (1024 * 1024)
        
        return output_path
        
    except Exception as e:
        print(f"Download failed: {e}")
        raise


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Download AIS sample data")
    parser.add_argument("--output", default="sample_ais.csv", help="Output CSV path")
    parser.add_argument("--vessels", type=int, default=50, help="Number of vessels")
    parser.add_argument("--points", type=int, default=500, help="Points per vessel")
    parser.add_argument("--days", type=int, default=7, help="Number of days to download in the AIS dataset")
    
    args = parser.parse_args()
    
    download_sample_ais(args.output, args.vessels, args.points, args.days)