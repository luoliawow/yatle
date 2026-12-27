#!/usr/bin/env python3
"""从 RDS 的需求表生成 RTM CSV 与追溯矩阵，并校验 IR/SR/AR 完整性。

用法（在任意目录）：
    python generate_rtm.py

修改需求时只改 RDS-yatle-v1.0.md，然后重新运行本脚本；
不要手改 RTM-yatle-v1.0.csv 或 TRACE-yatle-v1.0.md 中的父项关系。
初始生成后，RTM 中的“状态/基线/责任人”等人工列可按流程维护。
"""

from __future__ import annotations

import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent
RDS = BASE / "RDS-yatle-v1.0.md"
RTM = BASE / "RTM-yatle-v1.0.csv"
TRACE = BASE / "TRACE-yatle-v1.0.md"

IR_ID = re.compile(r"^IR-\d+$")
SR_ID = re.compile(r"^SR-[A-Z]+-\d+$")
AR_ID = re.compile(r"^AR-[A-Z]+-\d+$")
ANY_ID = re.compile(r"\b(?:IR-\d+|SR-[A-Z]+-\d+|AR-[A-Z]+-\d+)\b")
ITER = re.compile(r"I(\d)")

RTM_COLUMNS = [
    "层级",
    "ID",
    "摘要",
    "父项",
    "类型",
    "优先级",
    "目标迭代",
    "验收证据/成功度量",
    "基线",
    "状态",
    "责任人",
]


def cells_of(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def fail(errors: list[str]) -> None:
    print("需求校验失败：", file=sys.stderr)
    for e in errors:
        print(f"  - {e}", file=sys.stderr)
    sys.exit(1)


def main() -> None:
    text = RDS.read_text(encoding="utf-8")
    irs: list[dict] = []
    srs: list[dict] = []
    ars: list[dict] = []
    errors: list[str] = []

    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line.startswith("|"):
            continue
        first = cells_of(line)[0]
        if IR_ID.match(first):
            c = cells_of(line)
            if len(c) != 5:
                errors.append(f"RDS 第 {lineno} 行 IR 表格应为 5 列，实际 {len(c)} 列")
                continue
            irs.append(dict(id=c[0], statement=c[1], source=c[2], measures=c[3], priority=c[4], lineno=lineno))
        elif SR_ID.match(first):
            c = cells_of(line)
            if len(c) != 6:
                errors.append(f"RDS 第 {lineno} 行 SR 表格应为 6 列，实际 {len(c)} 列")
                continue
            srs.append(dict(id=c[0], statement=c[1], type=c[2], source_cell=c[3], sources=ANY_ID.findall(c[3]), acceptance=c[4], iteration=c[5], lineno=lineno))
        elif AR_ID.match(first):
            c = cells_of(line)
            if len(c) != 6:
                errors.append(f"RDS 第 {lineno} 行 AR 表格应为 6 列，实际 {len(c)} 列")
                continue
            ars.append(dict(id=c[0], parent_cell=c[1], parents=ANY_ID.findall(c[1]), target=c[2], statement=c[3], evidence=c[4], iteration=c[5], lineno=lineno))

    if errors:
        fail(errors)

    def check_unique(items: list[dict], kind: str) -> None:
        seen: dict[str, int] = {}
        for it in items:
            if it["id"] in seen:
                errors.append(f"{kind} 编号重复：{it['id']}（行 {seen[it['id']]} 与 {it['lineno']}）")
            seen[it["id"]] = it["lineno"]

    check_unique(irs, "IR")
    check_unique(srs, "SR")
    check_unique(ars, "AR")

    ir_by_id = {x["id"]: x for x in irs}
    sr_by_id = {x["id"]: x for x in srs}
    ar_by_id = {x["id"]: x for x in ars}

    for kind, items in (("IR", irs), ("SR", srs), ("AR", ars)):
        for it in items:
            if not it["statement"]:
                errors.append(f"{kind} {it['id']} 缺少必填陈述（RDS 第 {it['lineno']} 行）")
            if kind != "IR" and not it["iteration"]:
                errors.append(f"{kind} {it['id']} 缺少目标迭代")

    # IR 表“关键成功度量”里引用的 SR 必须存在
    for it in irs:
        for ref in ANY_ID.findall(it["measures"]):
            if ref not in sr_by_id:
                errors.append(f"IR {it['id']} 的关键成功度量引用了不存在的需求：{ref}")

    # SR 的来源只能是 IR；AR 的父项只能是 SR
    ir_children: dict[str, list[str]] = defaultdict(list)
    for it in srs:
        if not it["sources"]:
            errors.append(f"SR {it['id']} 没有来源 IR（RDS 第 {it['lineno']} 行）")
        for ref in it["sources"]:
            if ref not in ir_by_id:
                errors.append(f"SR {it['id']} 的来源不是有效 IR：{ref}（RDS 第 {it['lineno']} 行）")
            else:
                ir_children[ref].append(it["id"])

    sr_children: dict[str, list[str]] = defaultdict(list)
    for it in ars:
        if not it["parents"]:
            errors.append(f"AR {it['id']} 没有父 SR（RDS 第 {it['lineno']} 行）")
        for ref in it["parents"]:
            if ref not in sr_by_id:
                errors.append(f"AR {it['id']} 的父项不是有效 SR：{ref}（RDS 第 {it['lineno']} 行）")
            else:
                sr_children[ref].append(it["id"])

    # 覆盖率规则
    for it in irs:
        if not ir_children.get(it["id"]):
            errors.append(f"IR {it['id']} 未被任何 SR 引用")
    for it in srs:
        if not sr_children.get(it["id"]):
            errors.append(f"SR {it['id']} 未被任何 AR 引用")

    # 每个 AR 必须能上溯到至少一个 IR
    for it in ars:
        ok = False
        for srd in it["parents"]:
            if srd in sr_by_id and sr_by_id[srd]["sources"]:
                ok = True
                break
        if not ok:
            errors.append(f"AR {it['id']} 无法上溯到有效 IR")

    # 迭代编号检查（I0..I7；I8 为选修不在基线）
    for kind, items in (("SR", srs), ("AR", ars)):
        for it in items:
            nums = [int(x) for x in ITER.findall(it["iteration"])]
            if not nums:
                errors.append(f"{kind} {it['id']} 的目标迭代无法解析：{it['iteration']!r}")
            for n in nums:
                if n > 7:
                    errors.append(f"{kind} {it['id']} 的目标迭代超出 v1.0 基线范围：I{n}")

    if errors:
        fail(errors)

    # ---------------- RTM CSV ----------------
    rows: list[list[str]] = []
    for it in irs:
        rows.append(["IR", it["id"], it["statement"], "RR（见 RDS 2.1）", "初始需求", it["priority"], "—", it["measures"], "待所有者评审（基线暂缓）", "分析", "SE"])
    for it in srs:
        rows.append(["SR", it["id"], it["statement"], "、".join(it["sources"]), it["type"], "高", it["iteration"], it["acceptance"], "待所有者评审（基线暂缓）", "分析", "SE（Dev 评审）"])
    for it in ars:
        rows.append(["AR", it["id"], it["statement"], "、".join(it["parents"]), "分配需求", "高", it["iteration"], it["evidence"], "待所有者评审（基线暂缓）", "分析", "Dev（SE 验收）"])

    with RTM.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(RTM_COLUMNS)
        writer.writerows(rows)

    # ---------------- TRACE Markdown ----------------
    iter_children: dict[str, list[str]] = defaultdict(list)
    for it in ars:
        for tok in dict.fromkeys(ITER.findall(it["iteration"])):
            iter_children[f"I{tok}"].append(it["id"])

    lines: list[str] = []
    lines.append("# YATLE v1.0 需求追溯矩阵（自动生成）")
    lines.append("")
    lines.append("> 来源：`RDS-yatle-v1.0.md`（v1.0-RC3，待项目所有者评审；基线暂缓，2026-12-27）。本文件由 `generate_rtm.py` 从 RDS 需求表解析生成，请勿手改父项关系；修改 RDS 后重新运行脚本。状态与基线台账见 `RTM-yatle-v1.0.csv`。基线暂缓期间不得以本矩阵作为已锁定基线约束。")
    lines.append("")
    lines.append("## 1. 覆盖与完整性统计")
    lines.append("")
    lines.append("| 指标 | 结果 |")
    lines.append("|---|---|")
    lines.append(f"| IR 数量 | {len(irs)} |")
    lines.append(f"| SR 数量 | {len(srs)} |")
    lines.append(f"| AR 数量 | {len(ars)} |")
    lines.append(f"| 有 SR 子项的 IR | {sum(1 for it in irs if ir_children.get(it['id']))}/{len(irs)} |")
    lines.append(f"| 有 AR 子项的 SR | {sum(1 for it in srs if sr_children.get(it['id']))}/{len(srs)} |")
    lines.append(f"| 父项有效且可上溯到 IR 的 AR | {len(ars)}/{len(ars)} |")
    lines.append("| IR→SR→AR 孤儿项 | 0（校验通过） |")
    lines.append("| 当前状态 | **待项目所有者评审（基线暂缓）**；原 BR-001 未经所有者本人签署，不生效；暂停 I1 及后续开发/验收推进，不再新增基线或工作令；历史实施/自检状态见 RTM（不构成生效验收结论） |")
    lines.append("")
    lines.append("说明：SR 的“来源 IR”与 AR 的“父 SR”是追溯的权威字段；IR 表中的“关键成功度量”仅为示例，不构成完整映射。")
    lines.append("")
    lines.append("## 2. IR → SR 追溯矩阵")
    lines.append("")
    lines.append("| IR | 需求摘要 | 子 SR（数量） |")
    lines.append("|---|---|---|")
    for it in irs:
        kids = ir_children.get(it["id"], [])
        lines.append(f"| {it['id']} | {it['statement']} | {'、'.join(kids)}（{len(kids)}） |")
    lines.append("")
    lines.append("## 3. SR → AR 追溯矩阵")
    lines.append("")
    lines.append("| SR | 需求摘要 | 父 IR | 子 AR（数量） |")
    lines.append("|---|---|---|---|")
    for it in srs:
        kids = sr_children.get(it["id"], [])
        lines.append(f"| {it['id']} | {it['statement']} | {'、'.join(it['sources'])} | {'、'.join(kids)}（{len(kids)}） |")
    lines.append("")
    lines.append("## 4. AR 按迭代分布（跨迭代 AR 会在每个涉及迭代中各计一次）")
    lines.append("")
    lines.append("| 迭代 | AR 数量 | AR 列表 |")
    lines.append("|---|---|---|")
    for i in range(0, 8):
        tok = f"I{i}"
        kids = iter_children.get(tok, [])
        lines.append(f"| {tok} | {len(kids)} | {'、'.join(kids) if kids else '—'} |")
    lines.append("")
    lines.append("## 5. 校验规则（generate_rtm.py 自动执行）")
    lines.append("")
    lines.append("- 每个 IR 至少被一个 SR 引用；每个 SR 至少被一个 AR 引用；每个 AR 至少有一个有效父 SR，且能上溯到 IR。")
    lines.append("- IR/SR/AR 编号唯一；IR 的关键成功度量与 SR/AR 的父项引用均必须指向已存在的需求。")
    lines.append("- 所有 SR/AR 的目标迭代必须可解析且位于 I0–I7（I8 为选修，不在基线）。")
    lines.append("")
    TRACE.write_text("\n".join(lines), encoding="utf-8")

    # ---------------- 控制台摘要 ----------------
    print(f"RDS 解析成功：IR {len(irs)} 条，SR {len(srs)} 条，AR {len(ars)} 条。")
    print("覆盖校验通过：无孤儿 IR/SR/AR；全部 AR 可上溯到 IR。")
    print(f"已生成：{RTM.name}（{len(rows)} 行数据）、{TRACE.name}")
    print("AR 迭代分布：" + "，".join(f"I{i}={len(iter_children.get(f'I{i}', []))}" for i in range(0, 8)))


if __name__ == "__main__":
    main()
