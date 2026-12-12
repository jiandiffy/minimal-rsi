# Minimal RSI · 只修改 Harness 的关节跟踪实验

[最小 Agent 的消息循环](https://www.bilibili.com/video/BV11LWw6VEHW/) 同时用于解决任务和修改学习方法。实验中没有参数训练。模型、关节控制律、预览工具、评分办法保持固定，GPT-6-Luna 只能改写一条从观测条件到候选工具的映射。

## 从 Agent 到 RSI

1. [loop.py](loop.py) 的 `agent_loop` 建立局部消息列表。读到 Call 就执行工具，按编号写回结果，读到 Done 就返回。每次运行都有独立的调用上限。
2. [agent.py](agent.py) 的 Tracker 使用这个循环适应新关节。先试 P0R，从实测滞后和幅值比查表，再试表中的两个工具，保留探测误差最低的一个。只带工具名到同一任务的新初相位上评分。每项任务固定三次探测，另有一次不反馈给 Tracker 的计分。
3. [improve.py](improve.py) 的 Editor 也运行同一个循环。Luna 看设计集分组误差、现行规则和上轮验收结果，提交一条符号替换。edit 工具用修改后的表再次运行 Tracker。只有验证集平均误差严格降低才替换当前表。12 次提案结束后冻结各版本。
4. [experiment.py](experiment.py) 清空消息和试验记录，在相同的 256 个未见任务上独立运行各版 Tracker。跨任务保留的是选择试验的方法。外层编辑器、验收程序和 Luna 自身的参数没有改变。

例如第一条修改为 `{"cell":"12-17/high","first":"P16R","second":"P16L"}`。初始表对所有任务都尝试 P8R、P20S。接受修改后，只有测得滞后在 [12,18) 个采样点且幅值比至少 1.20 的任务改用 P16R、P16L。规则不直接指定最终答案。

## 复核与重跑

在 Python 3.12 环境中，从仓库根目录运行以下命令。复核已有 Luna 输出不需要登录。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python experiment.py verify evidence
```

复核程序先核对初始输入，再解析模型原始回复，重新计算每轮诊断、验收和继承，最后核对所有版本与评分表。成功时输出 Verified.。它能验证提案与测量的一致性，不能认证模型输出的来源。重画图片另需 Matplotlib。

```bash
python -m pip install matplotlib==3.11.2
python figures.py evidence
```

重新提出修改需要已登录的 Codex CLI，需有 gpt-6-luna 的访问权限。记录使用 macOS、codex-cli 0.177.1、推理强度 none。每次完整运行请求模型 12 次，会消耗模型额度。推理在新的只读目录中执行，程序只接受符合预设工具目录的符号规则。输出目录必须是新路径，超时或格式错误时保留已完成轮次。再次采样的编辑顺序和结果可能变化。

```bash
codex login status
python experiment.py live runs/new
python experiment.py verify runs/new
python figures.py runs/new
```

## 工具和任务

[tracking.py](tracking.py) 用固定 PD 控制单关节。工具名中的数字是提前读取参考轨迹的采样点数，范围为 0 到 40，间隔 4。R、S、L 分别表示不平滑、31 点和 57 点居中移动平均。33 个工具使用同一控制器。仿真使用预先给定的正弦轨迹，允许访问未来参考，不能访问未来观测。

探测时拟合实际角度的同频正弦、余弦系数，估计滞后和幅值比。滞后分界为 6、12、18、24、30 个采样点，幅值比分界为 1.08 和 1.20，恰好落在分界点时归入右侧。标签 12-17 表示连续区间 [12,18)，0-5 也包含负值。

设计、验证和测试分别使用独立的 96、96、256 个任务。每个任务含两条初相位不同的轨迹，机械参数、振幅、频率和指令延迟保持一致。每条轨迹先预热 1 秒，再计分 3 秒。每项任务先计算角度 RMSE，再对任务等权平均。全部表格使用 mrad。测试结果不写回编辑器。

## 实验结果

| Harness | 一次探测 | 两次探测 | 三次探测 | 三次后低于 40 mrad 的任务数 |
|---|---:|---:|---:|---:|
| H0 | 195.22 | 116.09 | 49.12 | 120 |
| H4 | 195.22 | 107.10 | 45.44 | 128 |
| H8 | 195.22 | 83.03 | 36.88 | 156 |
| H12 | 195.22 | 78.72 | 33.31 | 170 |
| 验证集选出的统一组合 | 195.22 | 91.79 | 48.23 | 117 |

![逐轮验证和测试误差](evidence/figures/progress.png)

最终表比初始表的平均误差低 32.19%。12 次修改通过 10 次，第 8、9 次被拒绝。第 0、4、8、12 轮的三段比较均得到改善。对照组在验证集上枚举 12 个统一工具组合，使用与规则编辑相同的候选验证次数。它不使用分组诊断和模型请求，算法总开销不同。交换相邻任务的工具对是一项事后检查，保持工具对出现次数，平均误差为 76.10 mrad。

![探测预算和四个任务子集](evidence/figures/transfer.png)

相对 H0，H12 在 142 个任务上改善，94 个持平，20 个退化。下图给出误差变化最大的正反两例。数据支持本轮实验中工具试选方法分阶段改善，未测量外层编辑器自身改写编辑算法的能力。

![轨迹和误差](evidence/figures/cases.png)

## 原始记录

- [初始消息](evidence/initial.json) 和 [逐轮原始提案与工具结果](evidence/edits.jsonl) 可按顺序还原每次请求。design 数组各列为条件、任务数、平均滞后、平均幅值比、平均角频率、当前工具对和平均误差。
- [历轮规则表](evidence/versions.json) 中未覆盖的条件使用初始组合。索引对应提案轮次，包括拒绝后未变化的版本。
- [汇总](evidence/summary.csv)、[逐任务明细](evidence/episodes.csv)、[统一工具对选择](evidence/grid.csv)、[交换检查](evidence/swapped.csv)。编号从 0 开始，两次和三次探测的结果均用探测阶段选出的工具在计分轨迹上独立测量。
