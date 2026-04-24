from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import List, Tuple

from dft_ai_sim.visualization_viewer import run_visualization_workflow


def _discover_run_folders(output_root: Path) -> List[Path]:
    """
    功能说明:
    扫描 outputs 根目录，发现可视化可用的 outputN 运行目录。

    输入参数说明:
    - output_root: 输出根目录，通常是 outputs。

    输出说明:
    - 返回按编号升序排列的 run 目录列表。

    核心逻辑说明:
    - 识别命名为 outputN 或 outputN_suffix 的目录。
    - 要求目录下存在 visualization_data 才视为可用。
    """
    if not output_root.exists():
        return []

    parsed: List[Tuple[int, Path]] = []
    for child in output_root.iterdir():
        if not child.is_dir():
            continue
        match = re.match(r"^output(\d+)(?:_.*)?$", child.name)
        if not match:
            continue
        if not (child / "visualization_data").exists():
            continue
        parsed.append((int(match.group(1)), child))

    parsed.sort(key=lambda x: x[0])
    return [item[1] for item in parsed]


def _prompt_user_choose_run(run_dirs: List[Path]) -> Path:
    """
    功能说明:
    在终端列出运行目录并让用户手动选择。

    输入参数说明:
    - run_dirs: 可选运行目录列表。

    输出说明:
    - 返回用户选择的目录路径。

    核心逻辑说明:
    - 不自动选最新目录，必须用户输入编号确认。
    """
    if not run_dirs:
        raise RuntimeError("No available outputN folders found under outputs/.")

    print("Available simulation runs:")
    for idx, path in enumerate(run_dirs, start=1):
        print(f"  {idx}. {path}")

    while True:
        raw = input("Select one run to visualize (enter index): ").strip()
        if not raw.isdigit():
            print("Invalid input. Please enter a number.")
            continue

        pick = int(raw)
        if 1 <= pick <= len(run_dirs):
            return run_dirs[pick - 1]

        print("Index out of range. Please try again.")


def _resolve_selected_run(output_root: Path, run_folder_arg: str | None) -> Path:
    """
    功能说明:
    解析用户指定或交互选择的运行目录。

    输入参数说明:
    - output_root: 输出根目录。
    - run_folder_arg: 命令行传入目录（可为空）。

    输出说明:
    - 返回最终用于可视化的目录路径。

    核心逻辑说明:
    - 若命令行传了 run-folder，则优先使用。
    - 支持传 outputN 名称或完整路径。
    - 若未传，则列出可用目录由用户手动选择。
    """
    if run_folder_arg:
        candidate = Path(run_folder_arg)
        if not candidate.exists():
            candidate2 = output_root / run_folder_arg
            if candidate2.exists():
                candidate = candidate2
            else:
                # 兼容 outputN -> outputN_suffix 的情况。
                alt = sorted(output_root.glob(f"{run_folder_arg}_*"))
                if len(alt) == 1 and alt[0].is_dir():
                    candidate = alt[0]

        if not candidate.exists():
            raise FileNotFoundError(f"Run folder not found: {run_folder_arg}")

        return candidate

    run_dirs = _discover_run_folders(output_root)
    return _prompt_user_choose_run(run_dirs)


def main() -> None:
    """
    功能说明:
    可视化入口脚本：用户手动选择某次仿真结果进行查看。

    输入参数说明:
    - --output-root: 输出根目录，默认 outputs。
    - --run-folder: 指定某次运行目录（如 output2 或绝对路径）。
    - --subject-id: 指定展示的被试ID。

    输出说明:
    - 打开可视化图窗。

    核心逻辑说明:
    - 不自动抓取最新结果。
    - 用户必须显式指定或手动选择要看的那次模拟。
    """
    parser = argparse.ArgumentParser(description="Visualization launcher for a selected simulation run")
    parser.add_argument(
        "--output-root",
        type=str,
        default="outputs",
        help="Root folder containing outputN run folders",
    )
    parser.add_argument(
        "--run-folder",
        type=str,
        default=None,
        help="Run folder to visualize (e.g., output2 or absolute path)",
    )
    parser.add_argument(
        "--subject-id",
        type=int,
        default=None,
        help="Subject id to visualize",
    )

    args = parser.parse_args()

    output_root = Path(args.output_root)
    selected_run = _resolve_selected_run(output_root, args.run_folder)
    print(f"Selected run folder: {selected_run}")

    run_visualization_workflow(output_dir=selected_run, subject_id=args.subject_id)


if __name__ == "__main__":
    main()
