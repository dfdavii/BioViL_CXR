from pathlib import Path

def combine_reports(mimic_path, openi_path, output_path):
    with open(mimic_path, "r") as f:
        mimic_text = f.read().strip()
    with open(openi_path, "r") as f:
        openi_text = f.read().strip()

    combined = mimic_text + "\n" + openi_text

    with open(output_path, "w") as f:
        f.write(combined)

    print(f"✅ Combined reports saved to {output_path}")
    print(f"Includes MIMIC: {len(mimic_text.splitlines())//3} | OpenI: {len(openi_text.splitlines())//3}")

if __name__ == "__main__":
    mimic_path = Path("/media/dfdavii/0ec6eb10-644f-4b9d-bc0c-8fbc6af8fd57/BioViL_CXR/data/processed/mimic_findings_impression.txt")
    openi_path = Path("/media/dfdavii/0ec6eb10-644f-4b9d-bc0c-8fbc6af8fd57/BioViL_CXR/data/processed/openi_findings_impression.txt")
    output_path = Path("/media/dfdavii/0ec6eb10-644f-4b9d-bc0c-8fbc6af8fd57/BioViL_CXR/data/processed/combined_findings_impression.txt")
    combine_reports(mimic_path, openi_path, output_path)

