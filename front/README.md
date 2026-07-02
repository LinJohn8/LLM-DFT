# LLM-DFT-JFSim Front Console

这是 LLM-DFT 项目的本地 Web 控制台。它不替代 `main.py`、`vis_analysis/run_vis_analysis_extended.py` 或已有可视化脚本，只是在浏览器中提供一个统一入口。

## 启动方式

推荐方式一：通过 `main.py` 启动前端。

```powershell
.\.venv\Scripts\python main.py --front
```

推荐方式二：通过专用启动脚本启动前端。

```powershell
.\.venv\Scripts\python start_front.py
```

推荐方式三：Windows 下双击或运行：

```powershell
.\start_front.bat
```

启动后会自动打开：

```text
http://127.0.0.1:8765/
```

如果不想自动打开浏览器：

```powershell
.\.venv\Scripts\python main.py --front --front-no-browser
```

如果端口被占用：

```powershell
.\.venv\Scripts\python main.py --front --front-port 8777
```

原始入口仍然可用：

```powershell
.\.venv\Scripts\python front\app.py
```

## 打包为 EXE

如果需要生成一个可双击启动的 Windows EXE，可以安装 PyInstaller：

```powershell
.\.venv\Scripts\python -m pip install pyinstaller
```

然后在项目根目录运行：

```powershell
.\.venv\Scripts\python -m PyInstaller --onefile --name LLM_DFT_Front start_front.py
```

生成文件位置：

```text
dist\LLM_DFT_Front.exe
```

运行该 EXE 后，会启动本地后端服务并自动打开网页前端。

注意：EXE 仍然需要项目目录中的 `main.py`、`dft_ai_sim/`、`vis_analysis/`、`data_source/`、`outputs/` 等文件夹来执行完整仿真与可视化。它更像“启动器”，不是把整个项目和数据全部打进一个单文件程序。

如果希望把整个项目连同依赖、脚本、示例数据一起做成完整安装包，建议后续使用 `onedir` 或安装包方式。
```

## 页面功能

1. `单次实验`
   - 从网页选择 CSV、AI 模式、机制模式、情境、样本数、轮次、线程数等参数。
   - 后台调用：

```powershell
python main.py ...
```

2. `8组正式实验`
   - 自动按以下条件顺序运行：
     - low_conflict × human_only
     - low_conflict × attention_only
     - low_conflict × evaluation_only
     - low_conflict × full_ai
     - high_conflict × human_only
     - high_conflict × attention_only
     - high_conflict × evaluation_only
     - high_conflict × full_ai

3. `生成可视化`
   - 后台调用：

```powershell
python vis_analysis\run_vis_analysis_extended.py ...
```

   - 默认支持 `outputs/50-50-engineer-way` 和固定 prior label CSV。

4. `输出浏览`
   - 浏览项目内的 PNG、PDF、CSV、JSON、MD、TXT 输出文件。
   - PNG 会直接在网页中预览。
   - PDF、CSV、JSON、MD、TXT 只显示数量和可展开清单，不在页面中展开表格或文档内容。

5. `任务与日志`
   - 查看后台任务状态和实时日志。
   - 支持停止当前任务。

## 注意事项

- LLM 模式会真实调用 `.env` 中配置的大模型 API。
- 前端只允许浏览项目目录内的文件，避免误读系统文件。
- 关闭前端服务请在启动终端按 `Ctrl+C`。
- 该前端不修改核心仿真逻辑，也不修改已有输出文件，除非你在网页中选择覆盖某个可视化输出目录。

