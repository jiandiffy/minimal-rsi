# Minimal RSI · 关节轨迹跟踪中的递归自我改进

一个 [Agent Loop](https://www.bilibili.com/video/BV11LWw6VEHW/) 只需要读回复、调工具、写回结果。这个实验让 GPT-6-Luna 调用关节仿真器，每轮提交六个前馈权重和一条供下一轮使用的改进规则。验证集上的角度均方根误差严格降低时，两者一起更新。测试轨迹只用于事后评分。

[agent.py](agent.py) 实现循环和反馈筛选，[luna.py](luna.py) 解析模型回复，[joint.py](joint.py) 计算动力学，[experiment.py](experiment.py) 组织实验和复核，[figures.py](figures.py) 生成图表。

## 复核与运行

用 Python 3.12，在仓库根目录执行以下命令。复核已有提案无需登录或再次请求模型。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python experiment.py verify evidence
```

复核会逐轮解析模型原始回复，重算训练信号和回合分数，检查共享首轮、验收、当前版本、结束条件及两份 CSV。成功时显示 `Verified four Luna histories, their shared first proposal and all scores.`。复核能发现仿真值与日志不一致，无法认证模型回复的来源。

若需重画图片，另装 Matplotlib。图片已随仓库提供。

```bash
python -m pip install matplotlib==3.11.2
python figures.py evidence
```

重新生成提案需要已登录且可用 `gpt-6-luna` 的 Codex CLI。实验采用 macOS、Python 3.12、NumPy 2.3.5 和 codex-cli 0.177.1，推理强度设为 `none`。模型通过 CLI 提交 JSON，程序只解析结构化参数。新实验共请求模型 33 次，消耗模型额度。环境种子不固定模型输出。

```bash
codex login status
python experiment.py live runs/new
python experiment.py verify runs/new
python figures.py runs/new
```

输出目录必须是新路径。超时、格式错误或越界会停止运行，先前完整轮次的日志保留。更换目录后可重新运行。

## 实验条件

只用环境种子 42。用独立随机流生成训练 12 条、验证 16 条、测试 64 条轨迹。所有组使用同一批轨迹，每条 300 步，每步 0.01 秒。控制器将固定 PD 力矩与六个 tanh 特征的线性组合相加，限幅为 ±25 N·m。初始权重为零。训练方向信号是特征与 PD 纠偏力矩乘积的平均值。每项权重限制在 [−12, 12]，验证误差保留九位小数后比较。

完整组沿用之前记录的种子 42 提案。三个对照组复用完整组首轮原始回复，重新仿真首轮，随后分别让 Luna 从第二轮起生成提案。每组有八次工具调用和一条结束回复。同一首轮只请求模型一次。前两项基线直接读取第 0、1 轮的控制器。

| 条件 | 第 2 轮起可见的信息 | 测试 RMSE (mrad) | 优于初始 PD 的轨迹数 |
|---|---|---:|---:|
| 初始 PD | 无前馈补偿 | 70.074 | — |
| 首轮权重 | 仅完成共享提案 | 65.725 | 61 |
| [完整反馈](evidence/42.jsonl) | 全部数值与规则历史 | 43.942 | 54 |
| [隐藏规则](evidence/masked.jsonl) | 所有新规则均以初始文本替代 | 47.967 | 58 |
| [隐藏方向](evidence/no_signal.jsonl) | 从整个上下文移除六维训练方向，保留分数 | 51.856 | 59 |
| [仅当前版本](evidence/current.jsonl) | 只给当前权重、规则、反馈和剩余预算 | 55.744 | 60 |

![各轮测试误差](evidence/figures/rounds.png)

完整反馈的总体 RMSE 下降 37.29%，但 10 条轨迹退化。左图中正值表示误差增加。右图在同一批轨迹上分别给转动惯量增加 0、0.25、0.50、0.75、1.00 kg·m²，其他条件不变。

![不同角频率和负载的误差](evidence/figures/diagnostics.png)

下图选取 RMSE 降幅最大和升幅最大的轨迹。上排为关节角度，下排比较参考运动所需的理论总力矩与网络输出的前馈分量。网络输入不含关节惯量，低频动作可能出现过补偿。每组只采样一次，组间差值包含模型生成的随机性，不能单独证明改写规则的普遍收益。未更新 Luna 基础参数，未做真机实验。

![两条典型轨迹的角度和力矩](evidence/figures/tracking.png)

## 数据说明

- [summary.csv](evidence/summary.csv) 每组九个状态。valid、test、mae、peak 与 load 列以 rad 计，improved 按每条轨迹的 RMSE 对比初始 PD。
- [episodes.csv](evidence/episodes.csv) 逐轨迹对照，编号从 0 开始。误差为 mrad，角频率为 rad/s，力矩为 N·m。
- JSONL 的第一行含系统提示。每行的 input 是当轮可见的最新消息，reply 是模型原始回复，output 是工具返回。完整输入由历史记录和 context 函数重建。最后一行是 finish。仅当前版本组第八轮重复第七轮权重，分数相等，程序拒绝更新。
