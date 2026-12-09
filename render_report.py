"""Build the Word and PDF reports from results/report_data.json using Quarto."""
from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "report"
FILENAME = "Report_Gebreslassie_Teklu_Reda_850170440_Gilad_Sarusi_204757983"
METHODS = {
    "hard": "Original DT",
    "fixed": "Soft DT",
    "tuned": "Soft DT (tuned alpha)",
    "adaptive": "Improved Soft DT",
}
LABELS = {
    "Adult": "Adult income",
    "Caravan": "Caravan insurance",
    "Churn": "Telecom churn",
    "Cells": "Cell images",
    "WineQuality-7cls": "White wine",
    "Digits-10cls": "Handwritten digits",
    "WineQuality-reg": "White wine",
    "AmesHousing": "Ames housing",
    "CommunitiesCrime": "Communities and Crime",
    "Deliveries": "Food deliveries",
    "SaratogaHouses": "Saratoga houses",
    "ChicagoRidership": "Chicago ridership",
}


def means(data, task):
    """The asset file stores [mean, SD] for each outer-fold metric."""
    return {
        dataset: {
            short: {metric: pair[0] for metric, pair in results[method].items()}
            for short, method in METHODS.items()
        }
        for dataset, results in data[task].items()
    }


def markdown_table(columns, rows, widths, align=None):
    align = align or "l" + "r" * (len(widths) - 1)
    marks = {"l": ":{}", "r": "{}:", "c": ":{}:"}
    alignment = [marks[a].format("-" * w) for a, w in zip(align, widths)]
    return "\n".join(
        "| " + " | ".join(row) + " |"
        for row in [columns, alignment, *rows]
    )


def scores_table(scores, info, metric):
    rows = []
    for dataset, methods in scores.items():
        values = [methods[method][metric] for method in METHODS]
        best = (max if metric == "AUC" else min)(values)
        # Keep a common precision within each row, respecting different target scales.
        precision = ".3f" if metric == "AUC" else (",.0f" if min(values) > 1000 else ".4f")
        cells = []
        for value in values:
            cell = format(value, precision)
            cells.append(f"**{cell}**" if value == best else cell)
        rows.append([LABELS[dataset], f"{info[dataset]['n']:,}", *cells])
    return markdown_table(["Dataset", "Cases", "Hard", "Fixed", "Tuned", "Adaptive"], rows, [27, 9, 12, 12, 12, 13])


def favorable_tests(tests, comparison, metric):
    return sum(row["A better"] and row["Significant after Holm"] for row in tests
               if row["Comparison"] == comparison and row["Metric"] == metric)


def evidence_table(tests):
    rows = []
    for label, method in [("Hard", "hard"), ("Fixed", "fixed"), ("Tuned", "tuned")]:
        comparison = f"{METHODS['adaptive']} vs {METHODS[method]}"
        counts = [str(favorable_tests(tests, comparison, m)) for m in ("AUC", "Accuracy", "MSE")]
        rows.append([f"Adaptive vs. {label.lower()}", *counts])
    return markdown_table(["Comparison", "Higher AUC", "Higher accuracy", "Lower MSE"], rows, [31, 20, 22, 18])


def results_tables(data):
    """Rows of the results table: Dataset | Method | Alpha | n | metric | value."""
    def alpha(text, method):
        if method == METHODS["tuned"]:  # one value when every fold chose the same alpha
            return re.sub(r"tuned \(mode (.+)\)", r"\1", text) + " (tuned)"
        match = re.fullmatch(r"NA \(tau=(.+), lambda=(.+)\)", text)
        if match:
            tau, lam = (re.sub(r"tuned \(mode (.+)\)", r"\1", part) for part in match.groups())
            return f"NA (τ = {tau}, λ = {lam})"
        return text

    def value(x):
        return f"{x:,.0f}" if abs(x) >= 1000 else (f"{x:.2f}" if abs(x) >= 10 else f"{x:.4f}")

    tables = {}
    for task, metrics in (("clf", ("Accuracy", "AUC")), ("reg", ("MSE",))):
        rows = [[LABELS[row["Dataset"]], row["Method"].replace("alpha", "α"), alpha(row["Alpha"], row["Method"]),
                 row["n"], row["Evaluation metric"], value(row["Evaluation Value"])]
                for row in data["results_table"]
                if row["Dataset"] in data[task] and row["Evaluation metric"] in metrics]
        tables[task] = markdown_table(["Dataset", "Method", "Alpha", "n", "Evaluation metric", "Evaluation Value"],
                                      rows, [27, 18, 23, 10, 11, 11], align="llcccc")
    return tables


def sensitivity_values(data, clf_names, reg_names):
    """Fixed soft tree: mean classification scores and geometric-mean MSE ratio to the hard tree."""
    def clf_at(curve, key, metric):
        return mean(data[curve][f"{name}|{key}"][metric] for name in clf_names)

    def mse_ratio(curve, key):
        logs = [math.log(data[curve][f"{name}|{key}"]["MSE"] / data["reg_alpha_curve"][f"{name}|0"]["MSE"])
                for name in reg_names]
        return math.exp(mean(logs))

    def table(first, curve, keys, labels):
        reg_curve = curve.replace("clf_", "reg_")
        rows = [["Classification AUC", *(f"{clf_at(curve, k, 'AUC'):.3f}" for k in keys)],
                ["Classification accuracy", *(f"{clf_at(curve, k, 'Accuracy'):.3f}" for k in keys)],
                ["Regression MSE ratio", *(f"{mse_ratio(reg_curve, k):.2f}" for k in keys)]]
        return markdown_table([first, *labels], rows, [26] + [9] * len(keys))

    alphas = ["0", "0.01", "0.02", "0.05", "0.1", "0.2", "0.5"]
    paths = ["1", "10", "100", "inf"]
    return {
        "alpha_table": table("α", "clf_alpha_curve", alphas, ["0", "0.01", "0.02", "0.05", "0.10", "0.20", "0.50"]),
        "n_table": table("n", "clf_n_curve", paths, ["1", "10", "100", "exact"]),
        "sens_a0_auc": clf_at("clf_alpha_curve", "0", "AUC"), "sens_a05_auc": clf_at("clf_alpha_curve", "0.05", "AUC"),
        "sens_a05_acc": clf_at("clf_alpha_curve", "0.05", "Accuracy"), "sens_a05_mse": mse_ratio("reg_alpha_curve", "0.05"),
        "sens_a50_auc": clf_at("clf_alpha_curve", "0.5", "AUC"), "sens_a50_mse": mse_ratio("reg_alpha_curve", "0.5"),
    }


def report_values(data):
    clf, reg = means(data, "clf"), means(data, "reg")
    facts = data["facts"]
    chicago_alpha_counts = data["reg_selected"]["ChicagoRidership"]["alpha"]
    chicago_alpha = max(chicago_alpha_counts, key=chicago_alpha_counts.get)
    comparison = f"{METHODS['adaptive']} vs {METHODS['hard']}"
    across = {row["Metric"]: row["Wilcoxon p (across datasets)"]
              for row in data["across"] if row["Comparison"] == comparison}
    chicago_test = next(row for row in data["tests"] if row["Dataset"] == "ChicagoRidership"
                        and row["Comparison"] == comparison and row["Metric"] == "MSE")

    def count(rows, predicate):
        n = sum(predicate(methods) for methods in rows.values())
        if n == len(rows) == 6:
            return "all six"
        return f"{n} of {len(rows)}"

    def mean_path_auc(paths):
        return mean(data["clf_n_curve"][f"{name}|{paths}"]["AUC"] for name in clf)

    def significant(comparison_with, metric):
        n = favorable_tests(data["tests"], f"{METHODS['adaptive']} vs {METHODS[comparison_with]}", metric)
        return "all six" if n == 6 else f"{n} of 6"

    def alpha_range(prefix):
        best = sorted(v for k, v in facts.items() if k.startswith(prefix))
        label = lambda x: "0" if x == 0 else f"{x:.2f}"
        return f"{label(best[0])} to {label(best[-1])}"

    tuned_gaps = [m["hard"]["Accuracy"] - m["tuned"]["Accuracy"] for m in clf.values()]
    assert min(tuned_gaps) >= 0, "text says tuned accuracy never exceeds the hard tree"
    not_better = [LABELS[d] for d, m in reg.items() if m["adaptive"]["MSE"] >= m["fixed"]["MSE"]]
    adaptive_fixed_mse = count(reg, lambda m: m["adaptive"]["MSE"] < m["fixed"]["MSE"])
    if not_better:
        adaptive_fixed_mse += " (all except " + ", ".join(not_better) + ")"
    saratoga_test = next(row for row in data["tests"] if row["Dataset"] == "SaratogaHouses"
                         and row["Comparison"] == f"{METHODS['adaptive']} vs {METHODS['fixed']}"
                         and row["Metric"] == "MSE")
    chicago_folds = chicago_alpha_counts[chicago_alpha]

    return {
        "clf": clf, "reg": reg,
        "clf_info": data["clf_info"], "reg_info": data["reg_info"],
        "classification_table": scores_table(clf, data["clf_info"], "AUC"),
        "regression_table": scores_table(reg, data["reg_info"], "MSE"),
        "evidence_table": evidence_table(data["tests"]),
        "auc_wins": count(clf, lambda m: m["adaptive"]["AUC"] > m["hard"]["AUC"]),
        "fixed_auc_wins": count(clf, lambda m: m["fixed"]["AUC"] > m["hard"]["AUC"]),
        "fixed_acc_losses": count(clf, lambda m: m["fixed"]["Accuracy"] < m["hard"]["Accuracy"]),
        "adaptive_acc_wins": count(clf, lambda m: m["adaptive"]["Accuracy"] > m["hard"]["Accuracy"]),
        "adaptive_fixed_both": count(clf, lambda m: all(m["adaptive"][k] > m["fixed"][k] for k in ("Accuracy", "AUC"))),
        "adaptive_fixed_mse": adaptive_fixed_mse,
        "tuned_acc_gap": 100 * max(tuned_gaps),
        "saratoga_p": saratoga_test["Holm-adjusted p"],
        "chicago_folds": "all ten" if chicago_folds == 10 else f"{chicago_folds} of ten",
        "sig_auc": significant("hard", "AUC"), "sig_acc": significant("hard", "Accuracy"), "sig_mse": significant("hard", "MSE"),
        "best_alpha_auc": alpha_range("best_alpha_n100_clf_auc|"), "best_alpha_mse": alpha_range("best_alpha_n100_reg_mse|"),
        **sensitivity_values(data, list(clf), list(reg)),
        "both_wins": count(clf, lambda m: all(m["adaptive"][k] > m["hard"][k]
                                              for k in ("Accuracy", "AUC"))),
        "mse_wins": count(reg, lambda m: m["adaptive"]["MSE"] < m["hard"]["MSE"]),
        "fixed_mse_wins": count(reg, lambda m: m["fixed"]["MSE"] < m["hard"]["MSE"]),
        "caravan_majority": facts["majority|Caravan"],
        "ames_reduction": 1 - reg["AmesHousing"]["adaptive"]["MSE"] / reg["AmesHousing"]["hard"]["MSE"],
        "delivery_seconds": 60 * (reg["Deliveries"]["hard"]["MAE"] - reg["Deliveries"]["adaptive"]["MAE"]),
        "one_path": mean_path_auc(1), "hundred_paths": mean_path_auc(100), "exact_paths": mean_path_auc("inf"),
        "chicago_ratio": reg["ChicagoRidership"]["fixed"]["MSE"] / reg["ChicagoRidership"]["hard"]["MSE"],
        "chicago_alpha": chicago_alpha, "chicago_count": chicago_alpha_counts[chicago_alpha],
        "lambda_zero": facts["t3_auc_gain_lam0_tau002"], "lambda_sixteen": facts["t3_auc_gain_lam16_tau002"],
        "small_nodes": facts["diag_u_small_mean"], "large_nodes": facts["diag_u_large_mean"],
        "chicago_p": chicago_test["Holm-adjusted p"], "auc_p": across["AUC"], "mse_p": across["MSE"],
        "wine_duplicates": facts["wine_dup_rows"], "wine_duplicate_share": facts["wine_dup_share"],
        "results_clf_table": results_tables(data)["clf"], "results_reg_table": results_tables(data)["reg"],
    }


def fill_template(template, values):
    """Resolve {{name}} or {{path.to.mean:.2f}}; unknown fields fail the build."""
    def substitute(match):
        path, _, spec = match[1].partition(":")
        value = values
        for key in path.split("."):
            value = value[key]
        return format(value, spec)

    return re.sub(r"\{\{([^{}]+)\}\}", substitute, template)


def compact_appendix_tables(docx):
    """Word: 9 pt, tight rows and fixed column widths for the long appendix tables (as in the PDF)."""
    with zipfile.ZipFile(docx) as source:
        parts = {name: source.read(name) for name in source.namelist()}
    xml = parts["word/document.xml"].decode("utf-8")

    # A page-break paragraph can land alone on an otherwise empty page; start the next paragraph on a new page instead.
    def break_before(match):
        marks, ppr = match[1], match[2]
        if ppr is None:
            return marks + "<w:p><w:pPr><w:pageBreakBefore /></w:pPr>"
        return marks + "<w:p>" + ppr + "<w:pageBreakBefore />"
    xml = re.sub(r'<w:p><w:r><w:br w:type="page"\s*/></w:r></w:p>((?:\s*<w:bookmark(?:Start|End)[^>]*/>)*)\s*'
                 r'<w:p>(<w:pPr>(?:<w:pStyle w:val="[^"]*"\s*/>)?)?', break_before, xml)
    start = xml.find("Appendix: Predictive performance")
    head, tail = xml[:start], xml[start:]
    # page 5 tables (sensitivity, significance): tight rows so the page fits as in the PDF
    middle = head.find("How stable are the gains?")
    head = head[:middle] + head[middle:].replace(
        '<w:pStyle w:val="Compact" />',
        '<w:pStyle w:val="Compact" /><w:spacing w:before="0" w:after="0" w:line="240" w:lineRule="auto" />')
    widths = "".join(f'<w:gridCol w:w="{w}" />' for w in (2300, 1650, 2100, 1150, 1050, 1050))
    tail = re.sub(r"<w:tblGrid>.*?</w:tblGrid>", f"<w:tblGrid>{widths}</w:tblGrid>", tail, flags=re.S)
    tail = tail.replace('<w:pStyle w:val="Compact" />',
                        '<w:pStyle w:val="Compact" /><w:spacing w:before="0" w:after="0" w:line="240" w:lineRule="auto" />')
    tail = re.sub(r"(<w:tc>.*?</w:tc>)", lambda m: m[1].replace(
        "<w:r><w:t", '<w:r><w:rPr><w:sz w:val="18" /><w:szCs w:val="18" /></w:rPr><w:t'), tail, flags=re.S)
    parts["word/document.xml"] = (head + tail).encode("utf-8")
    with zipfile.ZipFile(docx, "w", zipfile.ZIP_DEFLATED) as target:
        for name, data in parts.items():
            target.writestr(name, data)


def render_report():
    quarto = shutil.which("quarto")
    if quarto is None:
        raise SystemExit("Install Quarto and make the 'quarto' command available to render both reports.")
    data = json.loads((ROOT / "results" / "report_data.json").read_text(encoding="utf-8"))
    body = fill_template((SOURCE / "report.md").read_text(encoding="utf-8"), report_values(data))
    page_break = '<!-- page -->'
    word_break = '```{=openxml}\n<w:p><w:r><w:br w:type="page"/></w:r></w:p>\n```'
    typst_break = '```{=typst}\n#pagebreak()\n```'

    with tempfile.TemporaryDirectory() as temp:
        draft = Path(temp)
        word, pdf = (draft / (FILENAME + ext) for ext in (".docx", ".pdf"))
        pandoc = [quarto, "pandoc", "--from=markdown", "--columns=64"]
        (draft / "figures").mkdir()
        chart = Path("figures/fig0_routing_probability.png")
        shutil.copyfile(ROOT / chart, draft / chart)
        subprocess.run([*pandoc, "--reference-doc", str(SOURCE / "reference.docx"), "-o", str(word)],
                       input=body.replace(page_break, word_break), cwd=draft, text=True, check=True)
        compact_appendix_tables(word)
        typst = subprocess.run([*pandoc, "--to=typst"], input=body.replace(page_break, typst_break),
                               capture_output=True, text=True, check=True).stdout
        typeset = draft / "report.typ"
        typeset.write_text((SOURCE / "layout.typ").read_text(encoding="utf-8") + "\n" + typst,
                           encoding="utf-8")
        subprocess.run([quarto, "typst", "compile", str(typeset), str(pdf)], check=True)
        for result in (word, pdf):
            shutil.copyfile(result, ROOT / result.name)
            print(f"Rendered {result.name}")


if __name__ == "__main__":
    render_report()
