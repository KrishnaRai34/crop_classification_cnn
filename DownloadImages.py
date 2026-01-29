import os
import pandas as pd
import requests

# Load Excel
file_path = r"C:\Users\KrishnaNand.Rai\Desktop\ADM_data\ADM GCP RABI 22 jan 2026  data.csv"# change path if needed  
df = pd.read_csv(file_path)

# Ensure columns are correct
usin_col = "sid"
photo_col = "url"

# Output base folder
base_folder = r"D:\crop_claasification_cnn\Survey_image\22_jan"
os.makedirs(base_folder, exist_ok=True)

# Loop through rows
for _, row in df.iterrows():
    usin_id = str(row[usin_col]).strip()
    img_url = row[photo_col]
    
    # Skip if missing URL
    if pd.isna(img_url):
        continue
    
    # Create subfolder for USIN
    usin_folder = os.path.join(base_folder)
    os.makedirs(usin_folder, exist_ok=True)
    
    # Determine filename from URL
    img_name = os.path.basename(img_url.split("?")[0])  # remove query params if any
    img_path = os.path.join(usin_folder, img_name)
    
    try:
        # Download image
        r = requests.get(img_url, timeout=10)
        r.raise_for_status()
        
        with open(img_path, "wb") as f:
            f.write(r.content)
        
        print(f"Downloaded: {img_path}")
    except Exception as e:
        print(f"Failed for {img_url}: {e}")

print("Done!")
