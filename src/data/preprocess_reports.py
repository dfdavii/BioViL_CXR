from pathlib import Path

input_file = Path("data/processed/combined_findings_impression.txt")
output_file = Path("data/processed/cxr_for_tokenizer.txt")

with open(input_file, "r") as f_in, open(output_file, "w") as f_out:
    report_lines = []
    for line in f_in:
        line = line.strip()
        if line == "":
            if report_lines:
                # Join Findings + SEP + Impression
                report_text = " [SEP] ".join(report_lines)
                f_out.write(report_text + "\n")
                report_lines = []
        else:
            if line.startswith("Findings:"):
                report_lines.append(line.replace("Findings:", "").strip())
            elif line.startswith("Impression:"):
                report_lines.append(line.replace("Impression:", "").strip())
    # handle last report
    if report_lines:
        report_text = " [SEP] ".join(report_lines)
        f_out.write(report_text + "\n")

