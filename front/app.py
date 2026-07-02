from __future__ import annotations

import argparse
import json
import mimetypes
import os
import queue
import subprocess
import sys
import threading
import uuid
import webbrowser
from dataclasses import dataclass, field
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FRONT_START_HTML = Path(__file__).resolve().with_name("start.html")
FRONT_INDEX_HTML = Path(__file__).resolve().with_name("index.html")
FRONT_GUIDE_HTML = Path(__file__).resolve().with_name("guide.html")
FRONT_INFO_PAGES = {
    "/about": "#overview",
    "/about-data": "#data",
    "/about-mechanism": "#mechanism",
    "/about-trajectory": "#trajectory",
    "/about-llm": "#llm",
    "/about-output": "#output",
}
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765

MODE_ORDER = ["human_only", "attention_only", "evaluation_only", "full_ai"]
SCENARIO_RUNS = [
    ("low_conflict", "wellbeing_default"),
    ("high_conflict", "wellbeing_high_conflict"),
]


@dataclass
class Job:
    id: str
    name: str
    kind: str
    commands: list[list[str]]
    cwd: Path = PROJECT_ROOT
    status: str = "queued"
    created_at: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    started_at: str = ""
    ended_at: str = ""
    returncode: int | None = None
    current_command: str = ""
    log: list[str] = field(default_factory=list)
    process: subprocess.Popen[str] | None = None
    stop_requested: bool = False

    def append(self, text: str) -> None:
        for line in text.splitlines():
            self.log.append(line)
        if len(self.log) > 5000:
            self.log = self.log[-5000:]


JOBS: dict[str, Job] = {}
JOBS_LOCK = threading.Lock()
JOB_QUEUE: "queue.Queue[str]" = queue.Queue()
WORKER_STARTED = False


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _project_path(value: str | None, default: str | Path | None = None) -> Path:
    if not value:
        if default is None:
            return PROJECT_ROOT
        value = str(default)
    p = Path(value).expanduser()
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    return p.resolve()


def _is_under_project(path: Path) -> bool:
    try:
        path.resolve().relative_to(PROJECT_ROOT)
        return True
    except ValueError:
        return False


def _safe_file_path(value: str) -> Path:
    path = _project_path(unquote(value))
    if not _is_under_project(path):
        raise ValueError("Only files under the project root can be served.")
    return path


def _add_arg(cmd: list[str], flag: str, value: Any) -> None:
    if value is None:
        return
    value = str(value).strip()
    if value == "":
        return
    cmd.extend([flag, value])


def _main_command(payload: dict[str, Any], scenario_name: str | None = None, experiment_mode: str | None = None) -> list[str]:
    cmd = [sys.executable, "main.py"]
    _add_arg(cmd, "--env-file", payload.get("env_file") or ".env")
    _add_arg(cmd, "--input-csv", payload.get("input_csv"))
    _add_arg(cmd, "--ai-mode", payload.get("ai_mode") or "rule")
    _add_arg(cmd, "--llm-provider", payload.get("llm_provider"))
    _add_arg(cmd, "--experiment-mode", experiment_mode or payload.get("experiment_mode") or "full_ai")
    _add_arg(cmd, "--scenario-name", scenario_name or payload.get("scenario_name"))
    _add_arg(cmd, "--subject-start", payload.get("subject_start"))
    _add_arg(cmd, "--max-subjects", payload.get("max_subjects"))
    _add_arg(cmd, "--max-rounds", payload.get("max_rounds"))
    _add_arg(cmd, "--decision-threshold", payload.get("decision_threshold"))
    _add_arg(cmd, "--num-workers", payload.get("num_workers"))
    _add_arg(cmd, "--random-seed", payload.get("random_seed"))
    _add_arg(cmd, "--feedback-mode", payload.get("feedback_mode"))
    _add_arg(cmd, "--uncertainty-mode", payload.get("uncertainty_mode"))
    _add_arg(cmd, "--mapping-profile-version", payload.get("mapping_profile_version"))
    _add_arg(cmd, "--llm-generation-mode", payload.get("llm_generation_mode"))
    _add_arg(cmd, "--ai-signal-stability-mode", payload.get("ai_signal_stability_mode"))
    return cmd


def _vis_extended_command(payload: dict[str, Any]) -> list[str]:
    cmd = [sys.executable, "vis_analysis/run_vis_analysis_extended.py"]
    _add_arg(cmd, "--input-root", payload.get("input_root") or "outputs/50-50-engineer-way")
    _add_arg(cmd, "--output-dir", payload.get("output_dir") or "outputs/50-50-engineer-way/vis_analysis_extended_front")
    _add_arg(cmd, "--prior-label-csv", payload.get("prior_label_csv"))
    _add_arg(cmd, "--prior-group-col", payload.get("prior_group_col") or "prior_group_fixed")
    return cmd


def _create_job(name: str, kind: str, commands: list[list[str]]) -> Job:
    job = Job(id=uuid.uuid4().hex[:10], name=name, kind=kind, commands=commands)
    with JOBS_LOCK:
        JOBS[job.id] = job
    JOB_QUEUE.put(job.id)
    _ensure_worker()
    return job


def _ensure_worker() -> None:
    global WORKER_STARTED
    if WORKER_STARTED:
        return
    WORKER_STARTED = True
    threading.Thread(target=_job_worker, name="front-job-worker", daemon=True).start()


def _job_worker() -> None:
    while True:
        job_id = JOB_QUEUE.get()
        with JOBS_LOCK:
            job = JOBS.get(job_id)
        if not job:
            continue
        job.status = "running"
        job.started_at = _now()
        job.append(f"[{_now()}] Job started: {job.name}")
        try:
            for index, cmd in enumerate(job.commands, start=1):
                if job.stop_requested:
                    job.status = "stopped"
                    job.append(f"[{_now()}] Stop requested before command {index}.")
                    break
                job.current_command = " ".join(cmd)
                job.append(f"\n[{_now()}] Command {index}/{len(job.commands)}")
                job.append(job.current_command)
                process = subprocess.Popen(
                    cmd,
                    cwd=str(job.cwd),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                )
                job.process = process
                assert process.stdout is not None
                for line in process.stdout:
                    job.append(line.rstrip("\n"))
                    if job.stop_requested and process.poll() is None:
                        process.terminate()
                rc = process.wait()
                job.returncode = rc
                job.process = None
                if rc != 0:
                    job.status = "failed"
                    job.append(f"[{_now()}] Command failed with return code {rc}.")
                    break
            else:
                job.status = "completed"
                job.append(f"[{_now()}] Job completed successfully.")
        except Exception as exc:  # UI safety net
            job.status = "failed"
            job.append(f"[{_now()}] Job failed: {type(exc).__name__}: {exc}")
        finally:
            job.ended_at = _now()
            job.process = None
            JOB_QUEUE.task_done()


def _job_to_dict(job: Job, include_log: bool = False) -> dict[str, Any]:
    data = {
        "id": job.id,
        "name": job.name,
        "kind": job.kind,
        "status": job.status,
        "created_at": job.created_at,
        "started_at": job.started_at,
        "ended_at": job.ended_at,
        "returncode": job.returncode,
        "current_command": job.current_command,
        "log_tail": "\n".join(job.log[-60:]),
    }
    if include_log:
        data["log"] = "\n".join(job.log)
    return data


def _list_data_sources() -> list[dict[str, Any]]:
    folder = PROJECT_ROOT / "data_source"
    if not folder.exists():
        return []
    return [
        {"name": p.name, "path": str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"), "size": p.stat().st_size}
        for p in sorted(folder.glob("*.csv"))
    ]


def _list_output_roots() -> list[dict[str, Any]]:
    folder = PROJECT_ROOT / "outputs"
    if not folder.exists():
        return []
    roots = []
    for p in sorted(folder.iterdir(), key=lambda x: x.stat().st_mtime if x.exists() else 0, reverse=True):
        if p.is_dir():
            roots.append({"name": p.name, "path": str(p.relative_to(PROJECT_ROOT)).replace("\\", "/")})
    return roots


def _gallery(root_value: str | None) -> dict[str, Any]:
    root = _project_path(root_value or "outputs")
    if not root.exists():
        return {"root": str(root), "exists": False, "files": []}
    if not _is_under_project(root):
        raise ValueError("Gallery root must be under project root.")
    allowed = {".png", ".pdf", ".csv", ".md", ".txt", ".json"}
    files = []
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in allowed:
            rel = p.relative_to(PROJECT_ROOT)
            files.append(
                {
                    "name": p.name,
                    "relative": str(rel).replace("\\", "/"),
                    "folder": str(p.parent.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                    "suffix": p.suffix.lower(),
                    "size": p.stat().st_size,
                    "mtime": datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                    "url": "/file?path=" + str(rel).replace("\\", "/"),
                }
            )
    files.sort(key=lambda x: (x["folder"], x["name"]))
    return {"root": str(root.relative_to(PROJECT_ROOT)).replace("\\", "/"), "exists": True, "files": files}


def _env_path() -> Path:
    return PROJECT_ROOT / ".env"


def _read_env_text() -> dict[str, Any]:
    env_path = _env_path()
    sample_path = PROJECT_ROOT / ".env.sample"
    if env_path.exists():
        text = env_path.read_text(encoding="utf-8", errors="replace")
        source = ".env"
        exists = True
    elif sample_path.exists():
        text = sample_path.read_text(encoding="utf-8", errors="replace")
        source = ".env.sample"
        exists = False
    else:
        text = ""
        source = ""
        exists = False
    return {
        "path": str(env_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "source": source,
        "exists": exists,
        "text": text,
    }


def _save_env_text(text: str) -> dict[str, Any]:
    env_path = _env_path()
    backup = ""
    if env_path.exists():
        backup_path = PROJECT_ROOT / f".env.front_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        backup_path.write_text(env_path.read_text(encoding="utf-8", errors="replace"), encoding="utf-8")
        backup = str(backup_path.relative_to(PROJECT_ROOT)).replace("\\", "/")
    env_path.write_text(text.replace("\r\n", "\n"), encoding="utf-8", newline="\n")
    return {
        "path": str(env_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "backup": backup,
        "saved_at": _now(),
    }


def _select_folder(initial_value: str | None = None) -> dict[str, Any]:
    initial = _project_path(initial_value or ".")
    if not initial.exists() or not initial.is_dir():
        initial = PROJECT_ROOT
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        selected = filedialog.askdirectory(initialdir=str(initial), title="Select folder")
        root.destroy()
    except Exception as exc:
        return {"selected": "", "error": f"{type(exc).__name__}: {exc}"}

    if not selected:
        return {"selected": "", "error": ""}
    path = Path(selected).resolve()
    try:
        rel = str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")
    except ValueError:
        rel = ""
    return {"selected": str(path), "project_relative": rel, "error": ""}


INDEX_HTML = r"""
<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>LLM-DFT-JFSim 控制台</title>
  <style>
    :root { --ink:#18212f; --muted:#667085; --line:#d9e0ea; --paper:rgba(255,255,255,.88); --blue:#315f82; --teal:#2f7f73; --orange:#b9783a; --red:#a75d5d; --bg1:#f4efe6; --bg2:#e7f0ef; --shadow:0 18px 55px rgba(25,37,52,.12); }
    * { box-sizing: border-box; }
    body { margin:0; color:var(--ink); font-family:"Times New Roman","Microsoft YaHei",serif; background:radial-gradient(circle at 8% 10%,rgba(185,120,58,.18),transparent 26rem),radial-gradient(circle at 95% 0%,rgba(49,95,130,.16),transparent 25rem),linear-gradient(135deg,var(--bg1),var(--bg2)); min-height:100vh; }
    header { padding:34px 42px 24px; display:flex; justify-content:space-between; gap:24px; align-items:flex-end; }
    h1 { margin:0; font-size:38px; letter-spacing:-.03em; }
    .subtitle { margin-top:8px; color:var(--muted); font-size:16px; max-width:820px; line-height:1.55; }
    .pill { border:1px solid var(--line); padding:9px 13px; border-radius:999px; background:rgba(255,255,255,.65); color:var(--muted); white-space:nowrap; }
    main { padding:0 42px 38px; display:grid; grid-template-columns:1.05fr .95fr; gap:22px; }
    .card { background:var(--paper); border:1px solid rgba(255,255,255,.75); border-radius:24px; box-shadow:var(--shadow); overflow:hidden; backdrop-filter:blur(10px); }
    .card h2 { margin:0; padding:20px 22px 12px; font-size:23px; }
    .card .body { padding:0 22px 22px; }
    .tabs { display:flex; gap:8px; padding:0 22px 16px; flex-wrap:wrap; }
    .tab { border:1px solid var(--line); border-radius:999px; padding:9px 13px; background:#fff; cursor:pointer; color:var(--muted); }
    .tab.active { background:var(--ink); color:white; border-color:var(--ink); }
    .panel { display:none; } .panel.active { display:block; }
    label { display:block; font-size:13px; color:#475467; margin:13px 0 6px; }
    input, select, textarea { width:100%; border:1px solid var(--line); border-radius:12px; padding:10px 12px; background:rgba(255,255,255,.85); color:var(--ink); font-size:14px; font-family:Consolas,"Microsoft YaHei",monospace; }
    .grid2 { display:grid; grid-template-columns:1fr 1fr; gap:12px; } .grid3 { display:grid; grid-template-columns:repeat(3,1fr); gap:12px; }
    button { border:none; border-radius:14px; padding:11px 15px; background:var(--blue); color:#fff; cursor:pointer; font-weight:700; letter-spacing:.01em; box-shadow:0 8px 18px rgba(49,95,130,.22); }
    button.secondary { background:#fff; color:var(--ink); border:1px solid var(--line); box-shadow:none; } button.orange { background:var(--orange); } button.teal { background:var(--teal); } button.red { background:var(--red); }
    .actions { display:flex; gap:10px; margin-top:18px; flex-wrap:wrap; }
    pre { margin:0; padding:16px; background:#101827; color:#d8e4f2; border-radius:16px; min-height:260px; max-height:580px; overflow:auto; font-size:12px; line-height:1.5; }
    .jobs { display:grid; gap:10px; max-height:190px; overflow:auto; margin-bottom:14px; }
    .job { border:1px solid var(--line); border-radius:16px; padding:10px 12px; background:rgba(255,255,255,.7); cursor:pointer; }
    .job strong { display:block; font-size:14px; } .job small { color:var(--muted); }
    .status { display:inline-block; border-radius:999px; padding:2px 8px; font-size:12px; margin-left:8px; background:#eef2f7; }
    .status.running { background:#fff1d6; color:#8a5700; } .status.completed { background:#ddf4e8; color:#176b43; } .status.failed { background:#ffe2e2; color:#9c2d2d; }
    .gallery-controls { display:grid; grid-template-columns:1fr auto; gap:10px; }
    .gallery { display:grid; grid-template-columns:repeat(auto-fill,minmax(230px,1fr)); gap:14px; margin-top:18px; max-height:720px; overflow:auto; padding-right:4px; }
    .file { border:1px solid var(--line); border-radius:18px; background:rgba(255,255,255,.78); overflow:hidden; }
    .file img { width:100%; display:block; background:white; border-bottom:1px solid var(--line); }
    .file .meta { padding:10px 12px; font-size:12px; color:var(--muted); word-break:break-all; }
    .file a { color:var(--blue); text-decoration:none; font-weight:700; }
    .hint { font-size:13px; color:var(--muted); line-height:1.55; margin:8px 0 0; }
    .field-note { margin-top:6px; padding:8px 10px; border-left:3px solid rgba(49,95,130,.32); background:rgba(255,255,255,.52); border-radius:10px; }
    .output-note { margin-top:14px; padding:12px 14px; border:1px dashed rgba(49,95,130,.35); border-radius:14px; background:rgba(255,255,255,.55); color:#4b5d72; font-size:13px; line-height:1.55; }
    .artifact-summary { display:grid; grid-template-columns:repeat(auto-fit,minmax(110px,1fr)); gap:10px; margin-top:14px; }
    .artifact-chip { border:1px solid var(--line); border-radius:14px; padding:10px 12px; background:rgba(255,255,255,.72); color:#475467; }
    .artifact-chip strong { display:block; color:var(--ink); font-size:18px; }
    details.artifact-list { margin-top:12px; border:1px solid var(--line); border-radius:16px; background:rgba(255,255,255,.72); padding:10px 12px; }
    details.artifact-list summary { cursor:pointer; color:var(--blue); font-weight:700; }
    .artifact-links { columns:2; column-gap:22px; margin-top:10px; font-size:12px; }
    .artifact-links a { display:block; break-inside:avoid; color:#475467; text-decoration:none; margin-bottom:6px; word-break:break-all; }
    @media (max-width:1080px) { main { grid-template-columns:1fr; } header { display:block; } .pill { display:inline-block; margin-top:16px; } }
    @media (max-width:720px) { header, main { padding-left:18px; padding-right:18px; } .grid2,.grid3 { grid-template-columns:1fr; } h1 { font-size:30px; } }
  </style>
</head>
<body>
  <header><div><h1>LLM-DFT-JFSim 本地控制台</h1><div class="subtitle">从网页启动仿真、8组机制实验、extended 可视化分析，并直接浏览生成的 PNG/PDF/CSV。核心 Python 流程保持不变，前端只是把命令行收进一个仪表盘。</div></div><div class="pill" id="rootPill">Project Root</div></header>
  <main>
    <section class="card">
      <h2>运行流程</h2>
      <div class="tabs"><button class="tab active" data-tab="single">单次实验</button><button class="tab" data-tab="batch">8组正式实验</button><button class="tab" data-tab="vis">生成可视化</button><button class="tab" data-tab="gallery">输出浏览</button></div>
      <div class="body">
        <div class="panel active" id="single">
          <div class="grid2"><div><label>输入 CSV</label><select id="single_input_csv"></select></div><div><label>AI 模式</label><select id="single_ai_mode"><option>rule</option><option>llm</option></select></div></div>
          <div class="grid3"><div><label>LLM Provider</label><select id="single_llm_provider"><option value="">auto</option><option>deepseek</option><option>minimax_openai</option><option>minimax_anthropic</option></select></div><div><label>实验模式</label><select id="single_experiment_mode"><option>human_only</option><option>attention_only</option><option>evaluation_only</option><option selected>full_ai</option></select></div><div><label>情境</label><select id="single_scenario_name"><option>wellbeing_default</option><option>wellbeing_high_conflict</option><option>career_paths_example</option><option>auto</option></select></div></div>
          <div class="grid3"><div><label>起始 subject</label><input id="single_subject_start" value="1"></div><div><label>最大样本数</label><input id="single_max_subjects" value="10"></div><div><label>最大轮次</label><input id="single_max_rounds" value="25"></div></div>
          <div class="grid3"><div><label>线程数</label><input id="single_num_workers" value="2"></div><div><label>反馈模式</label><select id="single_feedback_mode"><option>engineering</option><option>paper</option></select></div><div><label>不确定性模式</label><select id="single_uncertainty_mode"><option>legacy</option><option>paper_aligned</option></select></div></div>
          <div class="grid2"><div><label>属性映射版本</label><select id="single_mapping_profile_version"><option>equal_weight</option><option selected>theory_weighted</option><option>resource_light</option></select></div><div><label>.env 文件</label><input id="single_env_file" value=".env"></div></div>
          <div class="actions"><button onclick="runSingle()">运行单次实验</button><button class="secondary" onclick="fillFormalSingle()">填入50-50正式参数</button></div>
        </div>
        <div class="panel" id="batch">
          <p class="hint">按 low/high conflict × HO/AO/EO/FA 顺序依次运行 8 个条件。LLM 模式会真实调用 API，请确认 `.env` 已配置。</p>
          <div class="grid2"><div><label>输入 CSV</label><select id="batch_input_csv"></select></div><div><label>AI 模式</label><select id="batch_ai_mode"><option>rule</option><option selected>llm</option></select></div></div>
          <div class="grid3"><div><label>LLM Provider</label><select id="batch_llm_provider"><option value="">auto</option><option selected>deepseek</option><option>minimax_openai</option><option>minimax_anthropic</option></select></div><div><label>最大样本数</label><input id="batch_max_subjects" value="100"></div><div><label>最大轮次</label><input id="batch_max_rounds" value="200"></div></div>
          <div class="grid3"><div><label>起始 subject</label><input id="batch_subject_start" value="1"></div><div><label>线程数</label><input id="batch_num_workers" value="8"></div><div><label>随机种子</label><input id="batch_random_seed" value="42"></div></div>
          <div class="grid3"><div><label>反馈模式</label><select id="batch_feedback_mode"><option selected>engineering</option><option>paper</option></select></div><div><label>不确定性模式</label><select id="batch_uncertainty_mode"><option>legacy</option><option selected>paper_aligned</option></select></div><div><label>属性映射版本</label><select id="batch_mapping_profile_version"><option>equal_weight</option><option selected>theory_weighted</option><option>resource_light</option></select></div></div>
          <div class="actions"><button class="orange" onclick="runBatch8()">运行8组实验</button></div>
        </div>
        <div class="panel" id="vis">
          <p class="hint">运行 `vis_analysis/run_vis_analysis_extended.py`，用于把已有 8 个输出文件夹汇总成论文图、表和报告。</p>
          <label>输入根目录</label><input id="vis_input_root" value="outputs/50-50-engineer-way"><label>输出目录</label><input id="vis_output_dir" value="outputs/50-50-engineer-way/vis_analysis_extended_front">
          <div class="grid2"><div><label>固定 prior label CSV</label><select id="vis_prior_label_csv"></select></div><div><label>Prior group 字段</label><input id="vis_prior_group_col" value="prior_group_fixed"></div></div>
          <div class="actions"><button class="teal" onclick="runVis()">生成可视化</button><button class="secondary" onclick="fillFormalVis()">填入v4正式参数</button></div>
        </div>
        <div class="panel" id="galleryPanel">
          <div class="gallery-controls"><input id="gallery_root" value="outputs/50-50-engineer-way/vis_analysis_extended_v4" /><button onclick="loadGallery()">刷新</button></div>
          <p class="hint">可预览 PNG；PDF/CSV/MD/TXT/JSON 会以链接打开。路径必须在项目目录内。</p><div class="gallery" id="gallery"></div>
        </div>
      </div>
    </section>
    <aside class="card"><h2>任务与日志</h2><div class="body"><div class="jobs" id="jobs"></div><div class="actions" style="margin-top:0;margin-bottom:12px"><button class="secondary" onclick="refreshJobs()">刷新任务</button><button class="red" onclick="stopCurrentJob()">停止当前任务</button></div><pre id="log">等待任务启动...</pre></div></aside>
  </main>
<script>
let currentJobId = null;
function $(id){ return document.getElementById(id); } function val(id){ return $(id).value.trim(); }
async function api(path, payload){ const init = payload === undefined ? {} : {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(payload)}; const res = await fetch(path, init); const data = await res.json(); if(!res.ok || data.ok === false) throw new Error(data.error || res.statusText); return data; }
function fillSelect(id, rows, prefer){ const el=$(id); el.innerHTML=''; rows.forEach(r=>{ const opt=document.createElement('option'); opt.value=r.path; opt.textContent=r.path; if(prefer && r.path.includes(prefer)) opt.selected=true; el.appendChild(opt); }); }
async function init(){ const options=await api('/api/options'); $('rootPill').textContent=options.project_root; fillSelect('single_input_csv',options.data_sources,'fixed_prior_no_subject_id'); fillSelect('batch_input_csv',options.data_sources,'fixed_prior_no_subject_id'); fillSelect('vis_prior_label_csv',options.data_sources,'prior_labels_seq_1_100'); document.querySelectorAll('.tab').forEach(btn=>btn.addEventListener('click',()=>switchTab(btn.dataset.tab))); refreshJobs(); loadGallery(); setInterval(refreshJobs,2500); setInterval(refreshCurrentLog,1800); }
function switchTab(name){ document.querySelectorAll('.tab').forEach(b=>b.classList.toggle('active',b.dataset.tab===name)); document.querySelectorAll('.panel').forEach(p=>p.classList.remove('active')); if(name==='gallery') $('galleryPanel').classList.add('active'); else $(name).classList.add('active'); }
function singlePayload(prefix){ return {input_csv:val(prefix+'_input_csv'), ai_mode:val(prefix+'_ai_mode'), llm_provider:val(prefix+'_llm_provider'), experiment_mode:val(prefix+'_experiment_mode'), scenario_name:val(prefix+'_scenario_name'), subject_start:val(prefix+'_subject_start'), max_subjects:val(prefix+'_max_subjects'), max_rounds:val(prefix+'_max_rounds'), num_workers:val(prefix+'_num_workers'), feedback_mode:val(prefix+'_feedback_mode'), uncertainty_mode:val(prefix+'_uncertainty_mode'), mapping_profile_version:val(prefix+'_mapping_profile_version'), env_file:val(prefix+'_env_file') || '.env'}; }
function batchPayload(){ return {input_csv:val('batch_input_csv'), ai_mode:val('batch_ai_mode'), llm_provider:val('batch_llm_provider'), subject_start:val('batch_subject_start'), max_subjects:val('batch_max_subjects'), max_rounds:val('batch_max_rounds'), num_workers:val('batch_num_workers'), random_seed:val('batch_random_seed'), feedback_mode:val('batch_feedback_mode'), uncertainty_mode:val('batch_uncertainty_mode'), mapping_profile_version:val('batch_mapping_profile_version'), env_file:'.env'}; }
async function runSingle(){ const data=await api('/api/run-main', singlePayload('single')); currentJobId=data.job.id; await refreshJobs(); await refreshCurrentLog(); }
async function runBatch8(){ const data=await api('/api/run-batch8', batchPayload()); currentJobId=data.job.id; await refreshJobs(); await refreshCurrentLog(); }
async function runVis(){ const data=await api('/api/run-vis-extended',{input_root:val('vis_input_root'), output_dir:val('vis_output_dir'), prior_label_csv:val('vis_prior_label_csv'), prior_group_col:val('vis_prior_group_col')}); currentJobId=data.job.id; await refreshJobs(); await refreshCurrentLog(); }
async function refreshJobs(){ const data=await api('/api/jobs'); const box=$('jobs'); box.innerHTML=''; data.jobs.forEach(j=>{ const div=document.createElement('div'); div.className='job'; div.onclick=()=>{currentJobId=j.id; refreshCurrentLog();}; div.innerHTML=`<strong>${j.name}<span class="status ${j.status}">${j.status}</span></strong><small>${j.created_at} · ${j.kind} · ${j.id}</small>`; box.appendChild(div); }); if(!currentJobId && data.jobs.length) currentJobId=data.jobs[0].id; }
async function refreshCurrentLog(){ if(!currentJobId) return; const data=await api('/api/job?id='+encodeURIComponent(currentJobId)); $('log').textContent=data.job.log || data.job.log_tail || ''; }
async function stopCurrentJob(){ if(!currentJobId) return; await api('/api/stop-job',{id:currentJobId}); await refreshJobs(); await refreshCurrentLog(); }
async function loadGallery(){ const data=await api('/api/gallery?root='+encodeURIComponent(val('gallery_root'))); const box=$('gallery'); box.innerHTML=''; data.files.forEach(f=>{ const div=document.createElement('div'); div.className='file'; const preview=f.suffix==='.png' ? `<a href="${f.url}" target="_blank"><img src="${f.url}" loading="lazy"></a>` : ''; div.innerHTML=`${preview}<div class="meta"><a href="${f.url}" target="_blank">${f.name}</a><br>${f.folder}<br>${Math.round(f.size/1024)} KB · ${f.mtime}</div>`; box.appendChild(div); }); }
function fillFormalSingle(){ $('single_ai_mode').value='llm'; $('single_llm_provider').value='deepseek'; $('single_experiment_mode').value='full_ai'; $('single_scenario_name').value='wellbeing_default'; $('single_subject_start').value='1'; $('single_max_subjects').value='100'; $('single_max_rounds').value='200'; $('single_num_workers').value='8'; $('single_feedback_mode').value='engineering'; $('single_uncertainty_mode').value='paper_aligned'; $('single_mapping_profile_version').value='theory_weighted'; }
function fillFormalVis(){ $('vis_input_root').value='outputs/50-50-engineer-way'; $('vis_output_dir').value='outputs/50-50-engineer-way/vis_analysis_extended_v4'; $('gallery_root').value='outputs/50-50-engineer-way/vis_analysis_extended_v4'; }
init().catch(err=>{ $('log').textContent='初始化失败：'+err.message; });
</script>
</body>
</html>
"""


class FrontHandler(BaseHTTPRequestHandler):
    server_version = "LLMDFTFront/1.0"

    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"[{_now()}] {self.address_string()} {fmt % args}")

    def _json(self, data: dict[str, Any], status: int = 200) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8")
        return json.loads(raw or "{}")

    def _serve_html(self, path: Path, fallback: str = "", inject_tab: str = "") -> None:
        if path.exists():
            text = path.read_text(encoding="utf-8", errors="replace")
        else:
            text = fallback
        if inject_tab:
            script = (
                "\n<script>\n"
                "window.addEventListener('load', function(){\n"
                f"  var targetTab = {json.dumps(inject_tab)};\n"
                "  if (targetTab && typeof switchTab === 'function') {\n"
                "    setTimeout(function(){ switchTab(targetTab); }, 120);\n"
                "  }\n"
                "});\n"
                "</script>\n"
            )
            text = text.replace("</body>", script + "</body>")
        body = text.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        self.send_header("Pragma", "no-cache")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _redirect(self, location: str) -> None:
        body = f"Redirecting to {location}".encode("utf-8")
        self.send_response(HTTPStatus.FOUND)
        self.send_header("Location", location)
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        self.send_header("Pragma", "no-cache")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        try:
            parsed = urlparse(self.path)
            if parsed.path == "/":
                self._serve_html(FRONT_START_HTML)
                return
            if parsed.path == "/index":
                tab = parse_qs(parsed.query).get("tab", [""])[0]
                self._serve_html(FRONT_INDEX_HTML, fallback=INDEX_HTML, inject_tab=tab)
                return
            if parsed.path == "/guide":
                self._serve_html(FRONT_GUIDE_HTML)
                return
            if parsed.path in FRONT_INFO_PAGES:
                self._redirect("/guide" + FRONT_INFO_PAGES[parsed.path])
                return
            if parsed.path == "/api/options":
                self._json({"ok": True, "project_root": str(PROJECT_ROOT), "data_sources": _list_data_sources(), "output_roots": _list_output_roots()})
                return
            if parsed.path == "/api/jobs":
                with JOBS_LOCK:
                    jobs = list(JOBS.values())
                jobs.sort(key=lambda j: j.created_at, reverse=True)
                self._json({"ok": True, "jobs": [_job_to_dict(j) for j in jobs]})
                return
            if parsed.path == "/api/job":
                job_id = parse_qs(parsed.query).get("id", [""])[0]
                with JOBS_LOCK:
                    job = JOBS.get(job_id)
                if not job:
                    self._json({"ok": False, "error": "Job not found"}, 404)
                    return
                self._json({"ok": True, "job": _job_to_dict(job, include_log=True)})
                return
            if parsed.path == "/api/gallery":
                root = parse_qs(parsed.query).get("root", ["outputs"])[0]
                self._json({"ok": True, **_gallery(root)})
                return
            if parsed.path == "/api/env":
                self._json({"ok": True, **_read_env_text()})
                return
            if parsed.path == "/file":
                path = _safe_file_path(parse_qs(parsed.query).get("path", [""])[0])
                if not path.exists() or not path.is_file():
                    self.send_error(404, "File not found")
                    return
                ctype = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
                data = path.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            self.send_error(404, "Not found")
        except Exception as exc:
            self._json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, 500)

    def do_POST(self) -> None:  # noqa: N802
        try:
            parsed = urlparse(self.path)
            payload = self._read_json()
            if parsed.path == "/api/run-main":
                job = _create_job("Single simulation", "main", [_main_command(payload)])
                self._json({"ok": True, "job": _job_to_dict(job)})
                return
            if parsed.path == "/api/run-batch8":
                commands = []
                for _, scenario_name in SCENARIO_RUNS:
                    for mode in MODE_ORDER:
                        commands.append(_main_command(payload, scenario_name=scenario_name, experiment_mode=mode))
                job = _create_job("8-condition batch simulation", "batch8", commands)
                self._json({"ok": True, "job": _job_to_dict(job)})
                return
            if parsed.path == "/api/run-vis-extended":
                job = _create_job("Extended visualization analysis", "vis_extended", [_vis_extended_command(payload)])
                self._json({"ok": True, "job": _job_to_dict(job)})
                return
            if parsed.path == "/api/stop-job":
                job_id = str(payload.get("id", ""))
                with JOBS_LOCK:
                    job = JOBS.get(job_id)
                if not job:
                    self._json({"ok": False, "error": "Job not found"}, 404)
                    return
                job.stop_requested = True
                if job.process and job.process.poll() is None:
                    job.process.terminate()
                job.append(f"[{_now()}] Stop requested from web UI.")
                self._json({"ok": True, "job": _job_to_dict(job)})
                return
            if parsed.path == "/api/save-env":
                text = str(payload.get("text", ""))
                self._json({"ok": True, **_save_env_text(text)})
                return
            if parsed.path == "/api/select-folder":
                self._json({"ok": True, **_select_folder(str(payload.get("initial", "")))})
                return
            self.send_error(404, "Not found")
        except Exception as exc:
            self._json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, 500)


def run_server(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, open_browser: bool = True) -> None:
    """Start the local web console and its lightweight backend API."""
    os.chdir(PROJECT_ROOT)
    server = ThreadingHTTPServer((host, port), FrontHandler)
    url = f"http://{host}:{port}/"
    print(f"LLM-DFT-JFSim front console is running at {url}")
    print("Press Ctrl+C to stop the server.")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping front console...")
    finally:
        server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="LLM-DFT-JFSim local web console")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--no-browser", action="store_true", help="Do not open the browser automatically")
    args = parser.parse_args()
    run_server(host=args.host, port=args.port, open_browser=not args.no_browser)


if __name__ == "__main__":
    main()

