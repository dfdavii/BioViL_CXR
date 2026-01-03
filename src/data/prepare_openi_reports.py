import pandas as pd
from pathlib import Path

def extract_openi_findings_impressions(csv_path, output_path):
    # Load the CSV file
    df = pd.read_csv(csv_path)

    lines = []
    for _, row in df.iterrows():
        findings = str(row.get("findings", "")).strip()
        impression = str(row.get("impression", "")).strip()

        # Only keep if both are not empty
        if findings and impression and findings.lower() != "nan" and impression.lower() != "nan":
            text = f"Findings: {findings}\nImpression: {impression}\n"
            lines.append(text)

    # Save to a text file
    with open(output_path, "w") as f:
        f.write("\n".join(lines))

    print(f"✅ Extracted {len(lines)} reports with both Findings + Impression")
    print(f"Saved to {output_path}")

if __name__ == "__main__":
    input_path = Path("/media/dfdavii/0ec6eb10-644f-4b9d-bc0c-8fbc6af8fd57/BioViL_CXR/data/raw/indiana_reports.csv")  # your CSV file
    output_path = Path("/media/dfdavii/0ec6eb10-644f-4b9d-bc0c-8fbc6af8fd57/BioViL_CXR/data/processed/openi_findings_impression.txt")
    extract_openi_findings_impressions(input_path, output_path)

