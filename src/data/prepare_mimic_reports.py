import json
from pathlib import Path

def extract_findings_impressions(json_path, output_path):
    # Load the JSON array
    with open(json_path, "r") as f:
        data = json.load(f)

    lines = []
    for report in data:
        findings = report.get("findings", "").strip()
        impression = report.get("impression", "").strip()

        # Only keep samples with both sections
        if findings and impression:
            text = f"Findings: {findings}\nImpression: {impression}\n"
            lines.append(text)

    # Save to file
    with open(output_path, "w") as f:
        f.write("\n".join(lines))

    print(f"✅ Extracted {len(lines)} reports with both Findings + Impression")
    print(f"Saved to {output_path}")

if __name__ == "__main__":
    input_path = Path("/media/dfdavii/0ec6eb10-644f-4b9d-bc0c-8fbc6af8fd57/BioViL_CXR/data/raw/train.json")  # your input file
    output_path = Path("/media/dfdavii/0ec6eb10-644f-4b9d-bc0c-8fbc6af8fd57/BioViL_CXR/data/processed/mimic_findings_impression.txt")
    extract_findings_impressions(input_path, output_path)




