"""
Download OpenI chest X-ray reports using the NIH OpenI API.
Save all reports in data/openi_reports/.
"""

"""
download_openi_api.py
---------------------
Fetches radiology reports and metadata from the OpenI dataset via API.
Saves JSON lines to `data/raw/openi_raw.json`.
"""

import os
import json
import requests
from tqdm import tqdm

def fetch_openi_reports(save_dir="../data/openi_reports", query="chest xray", max_results=5000):
    """
    Downloads radiology reports and metadata from the OpenI API.
    Saves each report as a JSON file.
    """
    os.makedirs(save_dir, exist_ok=True)

    base_url = "https://openi.nlm.nih.gov/api/search"
    params = {
        "query": query,
        "coll": "all",
        "m": max_results
    }

    print(f"Fetching OpenI reports for query: '{query}' ...")
    response = requests.get(base_url, params=params)

    if response.status_code != 200:
        print("Error:", response.status_code, response.text)
        response.raise_for_status()

    data = response.json()
    results = data.get("list", [])

    print(f"Found {len(results)} results. Saving JSON reports to {save_dir} ...")

    for item in tqdm(results, desc="Downloading reports"):
        pmcid = item.get("pmcid", "unknown")
        report_path = os.path.join(save_dir, f"{pmcid}.json")

        with open(report_path, "w") as f:
            json.dump(item, f, indent=2)

    print(f"✅ Done. Saved {len(results)} reports to {save_dir}")

if __name__ == "__main__":
    fetch_openi_reports()


