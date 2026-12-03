#!/usr/bin/env python3
"""
Build a new WAVE .wvm file from a CSV, using one existing <case> as the schema template.

What it does:
- Reads a template .wvm
- Uses one existing <case> as the structure blueprint
- Exports a CSV with one column for every non-identity attribute in that case
- Generates a new .wvm with ONLY new cases from the CSV rows

Requirements:
    pip install lxml
"""

from __future__ import annotations

import argparse
import csv
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from lxml import etree as ET


IGNORE_ATTRS = {"name"}  # structural identity attrs we keep from template


@dataclass(frozen=True)
class FieldSpec:
    header: str
    child_index_path: tuple[int, ...]   # path from <case> root to target element
    attr_name: str
    default_value: str


def parse_xml(path: Path) -> ET._ElementTree:
    parser = ET.XMLParser(remove_blank_text=False)
    return ET.parse(str(path), parser)


def get_model(root: ET._Element) -> ET._Element:
    model = root.find("model")
    if model is None:
        raise ValueError("Could not find <model> in the .wvm file.")
    return model


def get_cases(model: ET._Element) -> list[ET._Element]:
    cases = model.findall("case")
    if not cases:
        raise ValueError("Could not find any <case> elements in <model>.")
    return cases


def choose_template_case(cases: list[ET._Element], case_number: str | None) -> ET._Element:
    if case_number is None:
        return cases[0]
    for case in cases:
        if case.get("number") == case_number:
            return case
    raise ValueError(f"Could not find template case number {case_number!r}.")


def sibling_tag_index(elem: ET._Element) -> int:
    parent = elem.getparent()
    if parent is None:
        return 0
    same_tag = [c for c in parent if isinstance(c.tag, str) and c.tag == elem.tag]
    return same_tag.index(elem)


def display_token(elem: ET._Element) -> str:
    if elem.tag == "case":
        return "case"

    if "name" in elem.attrib:
        return f"{elem.tag}[{elem.attrib['name']}]"

    idx = sibling_tag_index(elem)
    return f"{elem.tag}[{idx}]"


def child_index_path_from_case(case_elem: ET._Element, elem: ET._Element) -> tuple[int, ...]:
    path: list[int] = []
    cur = elem
    while cur is not case_elem:
        parent = cur.getparent()
        if parent is None:
            raise RuntimeError("Element is not under the selected <case>.")
        path.append(parent.index(cur))
        cur = parent
    path.reverse()
    return tuple(path)


def locate_by_child_index_path(case_elem: ET._Element, path: Iterable[int]) -> ET._Element:
    cur = case_elem
    for idx in path:
        cur = cur[idx]
    return cur


def unique_header(existing: set[str], proposed: str) -> str:
    if proposed not in existing:
        existing.add(proposed)
        return proposed
    n = 2
    while f"{proposed}#{n}" in existing:
        n += 1
    final = f"{proposed}#{n}"
    existing.add(final)
    return final


def collect_field_specs(template_case: ET._Element) -> list[FieldSpec]:
    """
    Collect only BAS:CONSTANTS fields from the selected template case.
    """
    specs: list[FieldSpec] = []
    used_headers: set[str] = set()

    h = unique_header(used_headers, "case@number")
    specs.append(
        FieldSpec(
            header=h,
            child_index_path=(),
            attr_name="number",
            default_value=template_case.get("number", ""),
        )
    )

    for elem in template_case.iter():
        if elem is template_case:
            continue

        path_tokens = []
        cur = elem
        lineage = []
        while cur is not None and cur is not template_case:
            lineage.append(cur)
            cur = cur.getparent()
        for node in reversed(lineage):
            path_tokens.append(display_token(node))
        base = "/".join(path_tokens)

        # only keep BAS:CONSTANTS block entries
        if not base.startswith("block[BAS:CONSTANTS]"):
            continue

        path = child_index_path_from_case(template_case, elem)

        for attr_name, attr_val in elem.attrib.items():
            if attr_name in IGNORE_ATTRS:
                continue

            header = unique_header(used_headers, f"{base}@{attr_name}")
            specs.append(
                FieldSpec(
                    header=header,
                    child_index_path=path,
                    attr_name=attr_name,
                    default_value=attr_val,
                )
            )

    return specs


def write_schema_csv(specs: list[FieldSpec], out_csv: Path, include_template_row: bool) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    headers = [spec.header for spec in specs]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        if include_template_row:
            writer.writerow({spec.header: spec.default_value for spec in specs})


def is_blank_row(row: dict[str, str]) -> bool:
    return all((v is None or str(v).strip() == "") for v in row.values())


def build_new_cases_from_csv(
    template_case: ET._Element,
    specs: list[FieldSpec],
    csv_path: Path,
) -> list[ET._Element]:
    
    with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = [spec.header for spec in specs if spec.header not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(
                "CSV is missing required columns.\n"
                + "\n".join(missing[:25])
                + ("\n..." if len(missing) > 25 else "")
            )

        new_cases: list[ET._Element] = []

        for i, row in enumerate(reader, start=1):
            if is_blank_row(row):
                continue

            case_copy = deepcopy(template_case)

            for spec in specs:
                raw = row.get(spec.header, "")
                if raw is None or raw == "":
                    # blank means: keep template default
                    continue

                target = locate_by_child_index_path(case_copy, spec.child_index_path)
                target.set(spec.attr_name, raw)

            # if user left case@number blank, give it a generated number
            if not case_copy.get("number"):
                case_copy.set("number", str(i))

            new_cases.append(case_copy)

    if not new_cases:
        raise ValueError("CSV produced zero cases.")
    return new_cases


def replace_all_cases(model: ET._Element, new_cases: list[ET._Element]) -> None:
    old_cases = model.findall("case")
    if not old_cases:
        raise ValueError("No existing <case> elements to replace.")

    insert_at = model.index(old_cases[0])

    # preserve tail formatting from first/last case as best we can
    first_tail = old_cases[0].tail
    for c in old_cases:
        model.remove(c)

    for i, c in enumerate(new_cases):
        if i == len(new_cases) - 1:
            c.tail = first_tail
        model.insert(insert_at + i, c)


def cmd_export_schema(args: argparse.Namespace) -> None:
    tree = parse_xml(args.template_wvm)
    root = tree.getroot()
    model = get_model(root)
    cases = get_cases(model)
    template_case = choose_template_case(cases, args.template_case)

    specs = collect_field_specs(template_case)
    write_schema_csv(specs, args.out_csv, include_template_row=not args.no_template_row)



def cmd_generate(args: argparse.Namespace) -> None:
    tree = parse_xml(args.template_wvm)
    root = tree.getroot()
    model = get_model(root)
    cases = get_cases(model)
    template_case = choose_template_case(cases, args.template_case)

    specs = collect_field_specs(template_case)
    new_cases = build_new_cases_from_csv(template_case, specs, args.in_csv)

    replace_all_cases(model, new_cases)

    args.out_wvm.parent.mkdir(parents=True, exist_ok=True)
    tree.write(
        str(args.out_wvm),
        encoding="UTF-8",
        xml_declaration=True,
        pretty_print=False,
    )



def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Export a case schema CSV from a WAVE .wvm, then generate a new .wvm with only new cases."
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    p_export = sub.add_parser("export-schema", help="Export CSV columns from a template case")
    p_export.add_argument("template_wvm", type=Path)
    p_export.add_argument("out_csv", type=Path)
    p_export.add_argument("--template-case", default=None, help="Case number to use as template")
    p_export.add_argument("--no-template-row", action="store_true", help="Do not prefill a template row")
    p_export.set_defaults(func=cmd_export_schema)

    p_generate = sub.add_parser("generate", help="Generate a new .wvm from CSV rows")
    p_generate.add_argument("template_wvm", type=Path)
    p_generate.add_argument("in_csv", type=Path)
    p_generate.add_argument("out_wvm", type=Path)
    p_generate.add_argument("--template-case", default=None, help="Case number to use as template")
    p_generate.set_defaults(func=cmd_generate)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()