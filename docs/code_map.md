# 代码地图（code map）

这份文档回答三个问题：每个文件夹做什么、每个文件里有什么（函数、类、核心逻辑）、文件之间怎么互相调用。
想知道"某件事的代码在哪"，先看第 4 节的速查表。

---

## 1. 一句话理解整个项目

一个高层任务（例如 "Pick the cup from the counter and place it in the cabinet."）进来后：

1. **System 2**（Qwen2-VL + LoRA）看一帧画面，输出一串子任务（JSON）。
2. 把子任务**折叠**成一句 System 1 听得懂的官方指令。
3. **System 1**（冻结的 GR00T N1.5）按这句话，每次预测 16 步动作并全部执行（官方设置），在 RoboCasa 仿真器里执行，步数上限按任务读取官方值。
4. **仿真器**自己的 `_check_success()` 判断成败。模型不参与判定。

代码分三层：

```
scripts/、experiments/   命令行入口（只负责读参数、调用、打印）
        ↓ 调用
vla/                     真正的逻辑（可被导入、可被测试）
        ↓ 调用
第三方库（torch、transformers、peft、robocasa、gr00t）
```

---

## 2. 文件夹

| 文件夹 | 作用 |
| --- | --- |
| `vla/` | 项目的库代码。所有可复用的逻辑都在这里 |
| `vla/system1/` | System 1：冻结的 GR00T 策略的封装（只做推理） |
| `vla/system2/` | System 2：规划器、提示词、JSON 解析、指令折叠、离线评测 |
| `vla/sim/` | 仿真器相关：创建环境、读观测、跑一局、判成败、官方步数、指令表和模板、oracle 子任务链、特权状态日志 |
| `vla/eval/` | 实验网格：断点续跑、每回合一个结果文件、置信区间和配对检验 |
| `vla/data/` | 数据文件读写（jsonl） |
| `scripts/data/` | 数据处理流水线，编号 01 到 05，按顺序运行 |
| `scripts/train/` | 训练 System 2 的 LoRA |
| `scripts/eval/` | 评测脚本（实验网格、结果汇总、System 1 成功率、System 2 离线打分） |
| `scripts/sim/` | 仿真器上跑的脚本：闭环、能力探测、场景检查、渲染检查、指令采集 |
| `scripts/setup/` | Colab 环境安装和恢复（shell 脚本，加 patches/） |
| `experiments/` | 一次性实验，不属于主流程 |
| `configs/` | 代码要读的数据文件（18 个任务的官方指令表、65 个任务的指令模板、`experiments/` 实验配置） |
| `docs/` | 文档 |
| `tests/` | 自动测试，只用 CPU，不需要 GPU 和仿真器 |
| `robocasa/`、`robosuite/` | 第三方仿真器源码（git 忽略，不是你写的） |
| `exported_frames/`、`outputs/`、`weights/` | 数据、输出、权重（git 忽略，只在本机） |

---

## 3. 文件逐个说明

### 3.1 `vla/paths.py` ：所有路径只在这里定义
- 常量：`REPO_ROOT`（项目根目录）、`WEIGHTS_ROOT`（权重根目录，环境变量 `VLA_WEIGHTS` 可改）。
- 函数：
  - `gr00t_ckpt(name="atomic_seen")`：GR00T 检查点目录。`atomic_seen` 兼容 matpool 的嵌套目录和 Colab 的平铺目录，其他检查点放在 `weights/gr00t/<name>`；环境变量 `GR00T_CKPT` 优先。
  - `GR00T_CHECKPOINTS` / `gr00t_checkpoint(name)`：检查点注册表。每个检查点记录 HF 上的目录、训练数据、通常在哪种厨房评测、embodiment、data_config，以及是否已在本项目验证过（目前只有 `atomic_seen` 已验证）。
  - `atomic_instruction_templates()`：`configs/atomic_instruction_templates.json`（65 个原子任务的指令模板）的路径。
  - `system2_base()`：Qwen2-VL-2B-Instruct 基座模型目录。
  - `system2_lora()`：你训练的 LoRA 适配器目录。
  - `atomic_instruction_catalog()`：`configs/atomic_instruction_catalog.json` 的路径，不依赖当前目录。
- `python -m vla.paths` 会打印这些路径是否存在。

### 3.2 `vla/system1/gr00t_atomic_policy.py` ：System 1
- 类 `Gr00tN15AtomicSystem1`（只做推理，不负责执行环境）：
  - `__init__(model_path, embodiment_tag, denoising_steps, device)`：加载冻结的 GR00T 策略（`panda_omron` 数据配置，4 步去噪）。
  - `from_registry(name, denoising_steps, device)`：按注册表里的名字加载检查点，自动带上对应的 embodiment 和 data_config；未验证的检查点会打印警告。
  - `_build_groot_obs(obs, instruction)`：把仿真器的观测整理成 GR00T 需要的格式（三路 256×256 相机、状态向量、指令）。
  - `act(obs, instruction)`：核心方法，返回一块 `(16, 12)` 的动作（16 步，每步 12 维）。
- 常量：`VIDEO_KEYS`、`STATE_KEYS`、`ACTION_KEYS`（GR00T 的输入输出键名）。

### 3.3 `vla/system2/`：System 2

| 文件 | 内容 |
| --- | --- |
| `prompts.py` | `SUBTASK_PROMPT_TEMPLATE` 和 `build_subtask_prompt(instruction)`。训练和推理共用同一份提示词，里面有两个特殊连字符（U+2011），必须逐字节一致 |
| `subtask_parsing.py` | `parse_subtask_list(text)`：从模型输出里取出 JSON 数组，容忍 ``` 代码块包裹；`parse_subtasks_field(value)`：从数据集字段里读子任务列表，格式不固定也能处理 |
| `instruction_folding.py` | `fold_to_atomic_instruction(subtasks, fallback)`：用正则找出物体和目的地，拼成 "Pick the X from the counter and place it in the Y."，找不到就返回 fallback |
| `lora_key_remap.py` | `remap_adapter_key(key)`：把新版 transformers/peft 保存的 LoRA 权重名转成旧版（4.51.3）命名，否则会静默加载 0 个张量 |
| `qwen2vl_lora_planner.py` | 类 `System2Qwen2VLPlanner`：`__init__` 加载基座和 LoRA，`_load_adapter` 手动把适配器张量复制进模型（用上面的 remap），`plan(image, instruction)` 输入一张图和任务，输出子任务列表 |
| `offline_eval.py` | 离线评测的函数库：`OfflineEvalDataset`（读验证集）、`run_arm`（让一个"臂"跑完数据集）、`summarise`、`print_comparison`、`crop_upscale`（裁剪放大图片）、`extract_obj` 和 `extract_dest`（抽物体和目的地）等 |

### 3.4 `vla/sim/`：仿真器相关

| 文件 | 内容 |
| --- | --- |
| `horizons.py` | `OFFICIAL_ACTION_STEPS = 16`；`task_horizon(env_name)`：从 robocasa 注册表读官方步数上限；`resolve_max_steps(env_name, max_steps)`：显式给了就用显式值，否则用官方值 |
| `robocasa_env.py` | `make_env(env_name, split, seed)`：创建 RoboCasa 环境（接受带或不带 `robocasa/` 前缀的名字）；`reset_env(env)`：重置并只返回观测 |
| `observations.py` | `LANGUAGE_KEY`（官方指令的键名）；`read_task_instruction(obs, fallback, allow_generic_annotation)`：从观测里读任务指令；`read_agentview_rgb(obs)`：读右侧相机画面（兼容两种键名） |
| `rollout.py` | 数据类 `RolloutResult`；**`run_rollout(env, policy, obs, instruction, ...)`：整个项目唯一的"跑一局"循环**（见 5.1）。可选钩子 `before_step`、`after_step`，可选 `collect_frames` |
| `success.py` | `check_env_success(env)`：调用仿真器自己的 `_check_success()`，出错算失败；`episode_success(env, info)`：先看 `info["success"]`，再看 `_check_success()` |
| `instruction_catalog.py` | `load_instruction_catalog()`：读 18 个任务的官方指令；`normalize_sentence`：小写、去标点；`match_catalog_task(instruction, catalog)`：判断一句话是否等于某个官方指令。65 个任务的模板：`load_instruction_templates()`、`fill_template(template, values)`（填物体名）、`template_regex`、`match_template_task(sentence, templates)`（一句话属于哪个原子任务的句式） |
| `state_logger.py` | `StateLogger`：作为 `after_step` 钩子，每 N 步记录物体位置、是否被抓住、夹爪是否远离、抽屉/柜门关节状态（特权状态，只用于事后分析失败原因）；`chain_hooks(...)`：把多个钩子合成一个 |
| `task_chains.py` | 人工正确子任务（oracle）链：`Stage`、`ChainSpec`、`CHAINS`（OpenDrawerTakeOut、DeliverStraw、StackBowlsCabinet、CuttingToolSelection、CategorizeCondiments）、`run_chain(...)`（按阶段谓词切换、共享步数预算，报告宽松和严格成功）、`watch_stages(...)`（整句指令时只观察各阶段何时完成）、`drawer_side_from_robot` |
| `drawer_chain.py` | 最早的"开抽屉→取物"链的谓词和句子，`task_chains.py` 复用其中的 `drawer_open_fraction` |
| `trace_diagnostics.py` | `classify_subtask(text)`：给指令贴标签（pick、place、navigate、door_open、door_close、unknown）；`probe_state(obs)`：读夹爪开合、末端位置等，写进日志用，不参与判断 |

### 3.4b `vla/eval/`：实验网格

| 文件 | 内容 |
| --- | --- |
| `runner.py` | `EpisodeSpec`（条件、任务、种子、重复次数）；`expand_grid(...)`；`ResultStore`（每个回合一个 json，原子写入）；`run_grid(specs, run_one, store, limit)`：跳过已完成的回合，失败的记到 `errors.jsonl` 下次重试 |
| `stats.py` | `wilson_interval`（95% 置信区间）、`summarize`（按条件和任务汇总）、`paired_counts`（配对的不一致计数）、`mcnemar_exact_p` |

### 3.5 `vla/data/jsonl_io.py`
- `read_jsonl(path)`：逐行读，空行和坏行跳过并提示。
- `write_jsonl(path, records, append=False)`：逐行写，自动建目录。

### 3.6 `scripts/sim/`：在仿真器上跑的脚本

| 脚本 | 作用 |
| --- | --- |
| `run_hierarchical_closed_loop.py` | **完整闭环**：System 2 规划 → 折叠 → System 1 执行 → 仿真器判定。函数 `run_episode`、`main`。写 `outputs/closed_loop_trace.jsonl` |
| `probe_atomic_task.py` | **能力探测**：在指定任务和多个种子上直接让 System 1 跑，报告成功几次（用来确定哪些任务能做）。函数 `run_one` |
| `inspect_env_scene.py` | 重置一个环境，打印物体清单和几何信息，存三路相机图片。函数 `inventory` |
| `check_render.py` | 渲染自检：存三路相机 PNG，打印平均像素（接近 0 说明黑屏） |
| `check_task_chains.py` | 不加载策略，只检查 oracle 链：重置环境，打印两种句子、各阶段谓词初值，`--check-side` 用 OpenDrawer 自带的 `drawer_side` 校验计算出的抽屉方位 |
| `extract_atomic_instruction_templates.py` | 静态读取 robocasa 源码，生成 65 个原子任务的指令模板 `configs/atomic_instruction_templates.json`（不需要仿真器） |
| `probe_chain_open_drawer_then_take_out.py`、`probe_chain_stage2_diagnosis.py` | 开抽屉→取物链的早期探测（split/whole、handoff/native 两组对照） |
| `capture_atomic_instruction_catalog.py` | 对每个任务多个种子重置环境，收集官方指令字符串，写入指令表。函数 `capture_task`、`summarize` |

### 3.7 `scripts/eval/`
- `eval_system1_atomic_success.py`：多回合评测 System 1 的成功率。函数 `run_episode`、`save_video`（可选存 mp4）。
- `run_eval_grid.py`：**按 json 配置跑实验网格**（`configs/experiments/*.json`），模式 whole / chain / atomic，每个条件可指定检查点和固定指令（`{obj:名字}` 填物体名，用于语言探测），可断点续跑。
- `summarize_eval_grid.py`：汇总网格结果：成功率、95% 置信区间、配对 McNemar 检验。
- `eval_system2_planner_offline.py`：System 2 离线打分，对比 base、lora、lora_crop 三种"臂"，指标是 `instr_exact` 和 `obj_match`。只是命令行壳，逻辑在 `vla/system2/offline_eval.py`。

### 3.8 `scripts/train/train_system2_planner_lora.py`
LoRA 监督微调 Qwen2-VL。读训练和验证 jsonl（`read_jsonl`），用 `build_subtask_prompt` 构造提示词，保证和推理一致。函数：`load_jsonl_to_hf_dataset`、`parse_args`、`main`。

### 3.9 `scripts/data/`：数据流水线（按编号依次运行）

| 步骤 | 脚本 | 做什么 |
| --- | --- | --- |
| 1 | `01_export_episode_frames.py` | 从 robocasa 的 lerobot 数据集每 5 帧取一帧，导出 `exported_frames/episode_*/`（`sample_frames`、`read_episode_parquet`、`export_episode`） |
| 2 | `02_build_episode_index.py` | 把各回合合成 `train.jsonl` |
| 3 | `03_annotate_episode_subtasks.py` | 用 Qwen2-VL 给每个回合生成子任务列表（`load_vlm`、`uniform_sample_frames`、`generate_subtask_sequence`） |
| 4 | `04_split_train_val.py` | 清洗、过滤，**按回合**切分训练集和验证集（同一回合的左右两个视角不会分到两边），种子 42，验证集 10%（`clean_subtask_text`、`filter_and_clean_samples`、`split_by_episode`） |
| 5 | `05_inspect_dataset_sample.py` | 抽查第一条记录和第一张图 |

### 3.10 `experiments/restock_pantry/`
- `run_two_stage_rollout.py`：把复数指令拆成每个罐头一句，用"阶段检测器"在第一个罐头进柜时切换指令（用了 `run_rollout` 的 `before_step` 钩子）。结论：场景超出训练范围，不成功。
- `measure_reach_geometry.py`：测量机器人离目标有多远，用来排除"够不着"的猜测。

### 3.11 `scripts/setup/`
- `restore_colab.sh`：Colab 每次新会话用，从 Drive 恢复环境、权重、克隆仓库、装补丁、做渲染自检（约 13 分钟）。
- `install_colab.sh`：从零安装（约 90 分钟）。
- `patches/`：把 flash-attn 换成 PyTorch SDPA 的补丁和 robosuite 覆盖文件；`patches/robocasa-fixes/`：从上游同步的 robocasa 修复（目前是 PrepareCoffee 的成功判定），两个安装脚本都会自动打上。
- `fetch_gr00t_checkpoint.py`：按注册表名字下载其他 GR00T 检查点到 `weights/gr00t/<name>`，并打印其 metadata 供核对。

### 3.12 `tests/`
- `conftest.py`：`stub_heavy_imports` 夹具，把 torch、transformers、robocasa 等换成假的，让测试在没有 GPU 的机器上也能跑。
- `test_system2_text.py`：提示词逐字节、折叠、解析、权重名转换。
- `test_sim_helpers.py`：用假环境和假策略测 `run_rollout`、成功判断、指令读取、指令表、日志标签。
- `test_data_io_and_paths.py`：jsonl 读写、路径。
- `test_smoke_imports.py`：每个模块能导入，每个脚本 `--help` 能正常退出。
- `test_horizons.py`、`test_split_by_episode.py`、`test_state_logger.py`、`test_task_chains.py`、`test_eval_runner.py`、`test_grid_configs.py`：新增模块的测试（全部用假环境，不需要仿真器）。

### 3.13 其他
- `pyproject.toml`：包、pytest、ruff 的配置。
- `CLAUDE.md`：给 Claude Code 看的项目规则。
- `configs/atomic_instruction_catalog.json`：18 个任务的官方指令（在真实环境里采集）。
- `configs/atomic_instruction_templates.json`：65 个原子任务的指令模板（从源码提取）。
- `configs/experiments/`：实验网格配置（`p0_baseline.json`、`p3_oracle_chains_18.json`）。

---

## 4. 速查：某件事的代码在哪

| 想找的事 | 位置 |
| --- | --- |
| 权重、配置放哪 | `vla/paths.py` |
| System 2 的提示词 | `vla/system2/prompts.py` |
| 子任务怎么变成官方指令 | `vla/system2/instruction_folding.py` |
| 一局怎么跑 | `vla/sim/rollout.py` 的 `run_rollout` |
| 怎么判成功 | `vla/sim/success.py` |
| GR00T 怎么出动作 | `vla/system1/gr00t_atomic_policy.py` 的 `act` |
| LoRA 怎么加载 | `vla/system2/qwen2vl_lora_planner.py` 的 `_load_adapter` |
| 哪些任务能做 | `configs/atomic_instruction_catalog.json`、`scripts/sim/probe_atomic_task.py` |
| 每个任务给多少步 | `vla/sim/horizons.py` |
| 用哪个检查点 | `vla/paths.py` 的 `GR00T_CHECKPOINTS` |
| 组合任务怎么拆成原子任务 | `vla/sim/task_chains.py` |
| 跑一组对照实验 | `scripts/eval/run_eval_grid.py` + `configs/experiments/` |

---

## 5. 调用关系

### 5.1 完整闭环（最核心的一条链）

```
scripts/sim/run_hierarchical_closed_loop.py
 ├─ vla.paths                       取权重路径
 ├─ System2Qwen2VLPlanner           加载规划器
 │    ├─ vla.system2.lora_key_remap     转换 LoRA 权重名
 │    ├─ vla.system2.prompts            构造提示词
 │    └─ vla.system2.subtask_parsing    解析输出
 ├─ Gr00tN15AtomicSystem1           加载 System 1
 └─ 每个种子 run_episode:
      ├─ vla.sim.robocasa_env.make_env / reset_env   建环境
      ├─ vla.sim.observations                        读官方指令和画面
      ├─ planner.plan(画面, 指令)                    → 子任务列表
      ├─ vla.system2.instruction_folding             → 一句官方指令
      ├─ vla.sim.instruction_catalog                 对照指令表（只用于日志）
      ├─ vla.sim.rollout.run_rollout                 跑一局
      │     ├─ policy.act(obs, 指令)                 每 16 步取一次 16 步动作块（官方设置）
      │     ├─ env.step(...)
      │     └─ vla.sim.success.episode_success       每步判成败
      ├─ vla.sim.success.episode_success             最终判定
      └─ vla.data.jsonl_io.write_jsonl               写日志
```

### 5.2 `run_rollout` 的循环（核心代码）

```
每一步（最多 max_steps 步）:
    如果动作队列空了:  chunk = policy.act(obs, instruction)，取前 replan_steps 步放入队列（默认 16，即整块；5 只作为消融）
    取队首动作，转成环境格式，env.step(...)
    如果成功        → 结束（outcome = success）
    如果环境终止    → 结束（outcome = terminated）
    否则调用 after_step 钩子，继续
超过步数 → outcome = max_steps
```

四个脚本（闭环、探测、System 1 评测、restock 实验）都靠它跑，区别只在传的钩子不同。

### 5.3 谁依赖谁（库内部）

```
vla.paths  ←  system2/qwen2vl_lora_planner, system2/offline_eval, sim/instruction_catalog, 所有脚本
vla.sim.observations  ←  system1/gr00t_atomic_policy, sim/rollout, 各脚本
vla.sim.success  ←  sim/rollout
vla.sim.rollout  ←  闭环、探测、System 1 评测、restock 实验、sim/task_chains
vla.sim.horizons  ←  sim/rollout、各脚本
vla.sim.task_chains、vla.sim.state_logger、vla.eval.*  ←  run_eval_grid、check_task_chains
vla.system2.prompts  ←  qwen2vl_lora_planner（推理）, train 脚本（训练）
vla.system2.subtask_parsing  ←  qwen2vl_lora_planner, offline_eval
vla.system2.instruction_folding  ←  闭环脚本, offline_eval
vla.data.jsonl_io  ←  各脚本、训练脚本、04 脚本
```

库内部**没有循环依赖**：`paths` 是最底层，`sim/rollout` 和 `system2/*` 在中间，`scripts/` 在最上层。`vla/` 绝不导入 `scripts/` 或 `experiments/`。

### 5.4 数据到模型的链路

```
robocasa 数据集 ─01→ exported_frames/ ─02→ train.jsonl ─03(Qwen2-VL 标注)→ 带子任务的 jsonl
   ─04→ 训练集和验证集 ─train 脚本(LoRA)→ weights/system2_subtask_lora
                                              │
                                              └→ System2Qwen2VLPlanner 加载 → 闭环使用
```

训练和推理共用 `prompts.py`，所以提示词永远一致。

---

## 6. 容易混淆的几组名字

| 名字 | 区别 |
| --- | --- |
| `probe_atomic_task` vs `run_hierarchical_closed_loop` | 前者只用 System 1，直接用环境自带的指令；后者带上 System 2 规划和折叠 |
| `eval_system1_atomic_success` vs `probe_atomic_task` | 前者按固定任务多回合算成功率并可存视频；后者面向"这个任务模型会不会"的快速探测 |
| `eval_system2_planner_offline` vs 闭环 | 前者只评规划文字，不进仿真器；后者进仿真器看成败 |
| `trace_diagnostics` vs `success` | 前者只给日志贴标签，不决定成败；后者才是成败的唯一判定 |
