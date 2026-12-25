"""Create one independent copy of the diagnosis form, optionally prefilled.

--prefill reads a UTF-8 JSON object. All fields are optional:
  problem_type: 报错诊断 / 文档核对 / 自动判断
  test_case, error_log, kernel_cpp, document: {"path": "..."} or {"paste": "..."}
  kernel_cpp also accepts 未生成 / 未知. document also accepts {"link": "..."}.
  issue_description, doc_question, environment: text
  evidence_source: 环境与版本及源码 (default) / 本地 CANN 包
  cann_root: directory / 无. pro_source, isa_source: directory / 远程 / 无
  A nonempty cann_root selects the package unless evidence_source is explicit.
  Legacy limit and version fields preserve existing restrictions.
  scope: 仅诊断 / 修正文档 (only for 文档核对 and on explicit request)
"""

import argparse
import json
from pathlib import Path

TEMPLATE = Path(__file__).resolve().parents[1] / "assets" / "diagnosis-form.html"
SEED = '<script id="pd-seed" type="application/json">{}</script>'


def form_values(fields):
    """Map supplied materials to visible fields without interpreting their contents."""
    values = {}
    for key, field in (("issue_description", "issue"), ("doc_question", "doubt"),
                       ("environment", "env"), ("version", "version")):
        if key in fields:
            values[field] = fields.pop(key)
    options = {
        "problem_type": ("kind", {"报错诊断": "error", "文档核对": "docs", "自动判断": "error"}),
        "scope": ("scope", {"仅诊断": "diagnose", "修正文档": "fix", "修正已确认的文档错误": "fix"}),
        "evidence_source": ("evidenceMode", {"环境与版本及源码": "source", "本地 CANN 包": "cann"}),
    }
    for key, (field, choices) in options.items():
        if key in fields:
            values[field] = choices[fields.pop(key)]
    legacy_limit = fields.pop("limit", "无额外限制")
    if legacy_limit not in ("仅本地", "指定版本", "无额外限制"):
        raise ValueError("Unsupported legacy limit")
    if legacy_limit != "无额外限制":
        values["legacyLimit"] = legacy_limit
    if "version" in values:
        values["legacyVersion"] = values.pop("version")
    for key, field, mode_key in (("test_case", "testcase", "caseMode"), ("error_log", "log", "logMode"),
                                 ("kernel_cpp", "kernel", "kernelMode"), ("document", "doc", "docMode")):
        if key not in fields:
            continue
        item = fields.pop(key)
        if key == "kernel_cpp" and item in ("未生成", "未知"):
            values[mode_key] = "missing" if item == "未生成" else "unknown"
            continue
        if not isinstance(item, dict) or len(item) != 1:
            raise ValueError(f"{key} requires one material source")
        mode, text = next(iter(item.items()))
        if mode not in ("path", "paste") and not (key == "document" and mode == "link"):
            raise ValueError(f"Unsupported source for {key}")
        values[mode_key], values[field] = mode, text
    for key, field in (("pro_source", "pro"), ("isa_source", "isa"), ("cann_root", "cann")):
        if key not in fields:
            continue
        source = fields.pop(key)
        if not isinstance(source, str):
            raise ValueError("Source must be text")
        if source == "无":
            if field != "cann":
                values[field + "Mode"] = "none"
        elif source == "远程" and field != "cann":
            values[field + "Mode"] = "remote"
        else:
            values[field] = source
            if field != "cann":
                values[field + "Mode"] = "path"
    if "evidenceMode" not in values:
        values["evidenceMode"] = "cann" if values.get("cann", "").strip() else "source"
    if legacy_limit == "仅本地":
        for field in ("pro", "isa"):
            if values.get(field + "Mode", "remote") == "remote":
                values[field + "Mode"] = "none"
    if fields or not all(isinstance(value, str) for value in values.values()):
        raise ValueError("Unexpected fields or non-text material")
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prefill", type=Path)
    parser.add_argument("--developer", action="store_true",
                        help="Open 开发者定位问题 with the selected evidence source")
    args = parser.parse_args()
    html = TEMPLATE.read_text(encoding="utf-8")
    values = {}
    if args.prefill:
        fields = json.loads(args.prefill.read_text(encoding="utf-8-sig"))
        if not isinstance(fields, dict):
            parser.error("Expected a JSON object")
        if args.developer:
            keep = ("error_log", "cann_root", "test_case", "kernel_cpp", "pro_source", "isa_source",
                    "environment", "evidence_source", "limit", "version")
            fields = {key: fields[key] for key in keep if key in fields}
        try:
            values = form_values(fields)
        except (KeyError, TypeError, ValueError):
            parser.error("Invalid prefill data. See --help for supported fields.")
    if args.developer:
        values["developer"] = True
    if values:
        # A pasted log or document can contain a literal closing script tag.
        data = json.dumps(values, ensure_ascii=False).replace("<", r"\u003c")
        if html.count(SEED) != 1:
            parser.error("Missing form data slot")
        html = html.replace(SEED, SEED.replace("{}", data))
    with args.output.open("x", encoding="utf-8", newline="\n") as output:
        output.write(html)
    print(args.output.resolve().as_posix())


if __name__ == "__main__":
    main()
