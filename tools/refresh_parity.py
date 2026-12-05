#!/usr/bin/env python3
"""一条命令跑完「重新生成 parity fixture → 跑 parity → 同步 README 数字 → 全量验证」。

背景:parity fixture 由真实 GenZ 生成,隔一段时间就要重新生成一次;而 README 里
引用了案例数与实测误差 —— 手工同步迟早会忘,文档数字就会悄悄过期(本项目就出现过
「每个模型的 KV/token 都少一半」那类文档漂移)。

用法:
  python3 tools/refresh_parity.py                    # 生成 + 跑 parity + 改 README + 全量验证
  python3 tools/refresh_parity.py --no-readme        # 只生成 + 跑 parity
  python3 tools/refresh_parity.py --dry-run          # 只打印将要改什么
  GENZ_PYTHON=/tmp/genz_venv/bin/python python3 tools/refresh_parity.py

前置条件:装好 GenZ 的 Python 环境(GENZ_PYTHON 指向它,或当前解释器已能 import GenZ)。
"""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))

import gen_parity  # noqa: E402

READMES = ["README.md", "README.zh-CN.md"]

# parity 测试自己打印的那一行,两份 README 都原样引用了它
PARITY_LINE = re.compile(
    r"parity: \d+ cases, max rel err ttft=[\d.]+ tpot=[\d.]+ weights=[\d.]+ kv=[\d.]+"
)

# 「fixture 覆盖了哪些精度」那一段:整段重写,而不是零散替换数字 ——
# 重新生成之后 bf16/fp8-only 这类描述会失效,零散替换会留下自相矛盾的句子。
#
# 段落以「下一个二级标题」为界(而不是以某句话结尾),这样重写之后仍能再次匹配,
# 工具可以反复运行(idempotent)。
COVERAGE_EN = re.compile(r"The generator's matrix covers .*?(?=\n\n## )", re.DOTALL)
COVERAGE_ZH = re.compile(r"生成器的矩阵覆盖 .*?(?=\n\n## )", re.DOTALL)


def run(cmd):
    print(f"$ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)


def collect_and_write():
    python = os.environ.get("GENZ_PYTHON", sys.executable)
    print(f"== 1/4 用 GenZ 重新生成 fixture(python = {python})==", flush=True)
    cases = gen_parity.collect(python)
    gen_parity.FIXDIR.mkdir(parents=True, exist_ok=True)
    (gen_parity.FIXDIR / "parity.json").write_text(
        json.dumps({"cases": cases}, indent=2) + "\n"
    )
    gen_parity.emit_rust(cases, gen_parity.FIXDIR / "parity_data.rs")
    print(f"   写入 {len(cases)} 组 -> parity.json, parity_data.rs", flush=True)
    return cases


def run_parity():
    print("== 2/4 跑 parity 测试 ==", flush=True)
    r = run(["cargo", "test", "-p", "analyzer", "--test", "parity", "--", "--nocapture"])
    out = r.stdout + r.stderr
    line = None
    for ln in out.splitlines():
        if ln.startswith("parity:"):
            line = ln.strip()
    if r.returncode != 0:
        print(out[-4000:])
        raise SystemExit("parity 测试未通过 —— 先修模型再改文档")
    if line is None:
        print(out[-2000:])
        raise SystemExit("没抓到 parity 输出行")
    print(f"   {line}", flush=True)
    return line


def coverage_paragraph(cases):
    """按实际数据生成「fixture 覆盖」段落(中英各一份)。"""
    by_bits = {}
    for c in cases:
        by_bits[c["bits"]] = by_bits.get(c["bits"], 0) + 1
    order = ["bf16", "fp8", "int8", "int4", "fp32", "fp4", "int2"]
    seen = [b for b in order if b in by_bits] + [
        b for b in sorted(by_bits) if b not in order
    ]
    n = len(cases)
    detail = ", ".join(f"{b}×{by_bits[b]}" for b in seen)
    matrix = ", ".join(f"`{b}`" for b in seen)

    en = (
        f"The generator's matrix covers {matrix}. The checked-in fixture set holds "
        f"all {n} of those cases ({detail}), so the sub-byte precisions are covered by "
        f"the automated suite as well, on top of the dedicated `int4` golden above."
    )
    zh = (
        f"生成器的矩阵覆盖 {matrix}。仓库里签入的 fixture 就是这 {n} 组"
        f"({detail})—— sub-byte 档位也进了自动化用例,和上面那条专门的 int4 "
        f"金标准互为补充。"
    )
    return en, zh


def patch_readmes(cases, parity_line, dry_run=False):
    print("== 3/4 同步两份 README 的数字 ==", flush=True)
    n = len(cases)
    cov_en, cov_zh = coverage_paragraph(cases)
    changes = []
    for name in READMES:
        path = REPO / name
        text = path.read_text()
        orig = text

        # parity 输出行(两份 README 都原样引用)
        text = PARITY_LINE.sub(parity_line, text)

        # 案例数:英文 "**N golden cases**" / 中文 "**N 组**"
        text = re.sub(r"\*\*\d+ golden cases\*\*", f"**{n} golden cases**", text)
        text = re.sub(r"\*\*\d+ 组\*\*", f"**{n} 组**", text)

        # 覆盖段落整段重写
        if name == "README.md":
            text, cnt = COVERAGE_EN.subn(lambda _m: cov_en, text)
        else:
            text, cnt = COVERAGE_ZH.subn(lambda _m: cov_zh, text)
        if cnt != 1:
            raise SystemExit(
                f"{name}: 没能唯一定位「fixture 覆盖」段落(匹配到 {cnt} 处)—— "
                "请手工核对该段落,别让正则乱改"
            )

        if text != orig:
            if not dry_run:
                path.write_text(text)
            changes.append((name, "会改动" if dry_run else "已更新"))
        else:
            changes.append((name, "无变化"))
    for name, what in changes:
        print(f"   {name}: {what}", flush=True)
    if dry_run:
        print("   (dry-run,未落盘)", flush=True)


def verify():
    print("== 4/4 全量验证 ==", flush=True)
    ok = True
    for cmd, label in [
        (["cargo", "fmt", "--all", "--check"], "fmt"),
        (["cargo", "clippy", "--workspace", "--all-targets", "--", "-D warnings"], "clippy"),
        (["cargo", "test", "--workspace"], "test"),
    ]:
        r = run(cmd)
        status = "OK" if r.returncode == 0 else "FAIL"
        print(f"   {label}: {status}", flush=True)
        if r.returncode != 0:
            ok = False
            print((r.stdout + r.stderr)[-3000:])
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-readme", action="store_true", help="不修改 README")
    ap.add_argument("--dry-run", action="store_true", help="只打印将要改什么")
    ap.add_argument("--no-verify", action="store_true", help="跳过全量验证")
    args = ap.parse_args()

    cases = collect_and_write()
    parity_line = run_parity()
    if not args.no_readme:
        patch_readmes(cases, parity_line, dry_run=args.dry_run)
    if not args.no_verify and not args.dry_run:
        if not verify():
            raise SystemExit("全量验证未通过")
    print("\n完成。", flush=True)


if __name__ == "__main__":
    main()
