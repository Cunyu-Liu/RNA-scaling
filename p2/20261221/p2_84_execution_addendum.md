# P2.84 执行补充：100M 预算 × 等量读出负例

2026-年 12 月 21 日。本补充记录 `protocol/interaction_plan.md` 的实现细节，不把计划单元写成结果。

## 输入身份

- 标准 2B 清单：`RNA-Sc-100M_s17`，manifest SHA256 `933e25d85dc372b80bcdace77ffffc613c4eeda44b6aefdd0d2e1bf841d0f746`；实际 checkpoint 1,900,122,218 nt，文件 SHA256 `7e73e31317b7a4eac601356942bff4dd885729556f5255b9c079b61749d3bb45`。
- 标准 5.9B 清单：`RNA-Sc-100M_s17_b59`，manifest SHA256 `2ec330f4666fbcc396cfaf0dce251a7f610483abd6d97950f3d5f1c40b342dd0`；实际 checkpoint 5,800,296,014 nt，文件 SHA256 `c247205b6b7de20fe8121518fe9827d29de31b61452e29c4085e1a459145987f`。
- `bpRNA_parsed.parquet` SHA256 `20d4ed56fa4f1d6e485cb48fe7b0b4d11bfe0fda2049904622dcc35874d15c51`。两台服务器读取值一致。
- 两份权重和 Parquet 位于共享路径 `/teams/HoulabData_1788502323/liucunyu/rna-sc-p2/`，29375 可直接读取。

## 数据与实现

旧 900/100/150 划分的逐条序列和旧标签签名与 P2.28 provenance 完全一致。过滤非 ACGU 字符后，训练集 12 条、验证集 1 条、开发测试集 2 条的旧配对坐标发生偏移。P2.84 按保留字符位置重映射标签，旧划分仅用于选择相同序列；不得把修正后的签名与旧缓存标签签名混用。表征缓存只依赖序列 ID，仍可按旧签名读取。

固定教师为独立 650M s17 编码器的 P2.28 avg4 缓存，教师仅在 900 条训练序列上以修复后的负例挖掘训练 6 轮，种子 8401。教师、top-10 候选池和验证/开发测试池对四个格子一致。100M 两档预算使用相同 avg4 层规则。

每个头种子生成一次训练和验证清单，并在两档预算间核对散列。正例统一为参考配对与教师池的交集；每格负例数取 `min(3×正例数, 可用挖掘负例数, 可用池内负例数)`。两臂去重、排除参考配对、无放回抽样。训练和验证使用各自固定的 A/B 清单，早停损失也只对同一清单计算。每个头保存参数、逐轮损失、步数、清单散列和 checkpoint 散列。12 个头全部训练后，先在验证集完成全部校准并写入 `freeze_manifest.json`，再进入开发测试集评测。训练日志汇总为 `training_log.csv`，共享候选保存为 `candidate_pools.json`。

AP 沿用项目历史口径：对每个池内正例，分子为分数不低于它的正例数，分母为分数不低于它的全部候选数，再对正例求平均；并列分数按该公式处理。F1 使用修复后的 GU 互补表与互不重叠区间动态规划。每格仅在完整验证集校准，所有头和校准写入 freeze manifest 后评估开发测试集。

## 证据定位

该面板的 150 条全部来自旧 Parquet 的 `validation`  split，属于历史开发面板。本轮没有家族/同源簇映射，不进行簇重采样，不把 RNA bootstrap 区间写成独立家族确认。主估计量为逐 RNA、三种子平均后的 AP 与 F1 交互差，区间仅描述该开发面板的序列抽样敏感性。一个编码器种子对应的区间不包含预训练随机性。

## 运行状态与执行记录

### 环境与调度

运行环境使用项目既有 `venv-core`（PyTorch 2.8.0+cu128）。辅助服务器 29874（RTX 5090，PlmGGO）在本轮实测 CUDA 正常；主服务器 29375 显存当时被其他任务占满，其旧等待器已停止。最终在辅助服务器用 `venv-core` 执行，结果直接写入两台服务器共享的 `/teams/HoulabData_1788502323/liucunyu/rna-sc-p2/results/P2_84_budget_readout`，并镜像到主服务器 `/home/cunyuliu/rna-sc-p2/p2_84_budget_readout/results/P2_84_budget_readout`。共享目录结果在两台服务器逐字节一致。

### 失败尝试与修复

- 首次启动（attempt1）因教师输入维度取自错误的默认值报错，已修正为从 650M 缓存特征维度初始化教师（`Derive P2.84 teacher dimension from cached features`）。
- 第二次启动（attempt2）中 5.9B 头与 2B 头共用检查点文件名，导致 5.9B 复用 2B 权重并在加载时报预算不符。旧目录保留为 `results/P2_84_budget_readout_attempt2_failed`；修复方式为检查点与元数据文件名加入预算标识，加载时校验 `budget` 字段。
- attempt3 使用修复后脚本在辅助服务器完成全部 12 个头训练（2B 各头损失曲线与失败尝试逐位一致，5.9B 各头独立训练）。原纯 Python 解码动态规划使验证集网格校准过慢（每头十余分钟），故增加 `scripts/p2_84_accel.c` 与其 ctypes 封装 `scripts/p2_84_accel.py`，只替换 `p26.decision_matrix` 与 `p26.nussinov`。加速版在 20/40/80 nt 随机矩阵（含人工并列分数）上与原实现逐位一致，300 nt 序列解码由 0.32 秒降至 0.007 秒；随后以 `scripts/run_p2_84_accel.py` 从已训练检查点与缓存续跑。
- 首次评估汇总时对含空值 AP 的 RNA 使用 `np.nanmean` 报错，已修正汇总与配对函数跳过 `None`/非有限值；保留已冻结的 12 格校准与开发测试预测重跑收尾。

### 最终结果与核验

- 运行命令：`flock -n $BASE/.p2_84.lock $PY -u scripts/run_p2_84_accel.py --src $HOME_DIR/src --base $BASE --out $BASE/results/P2_84_budget_readout --device cuda:0 --teacher-seed 8401 --teacher-epochs 6`。
- 12 个读出头全部完成；三份臂×种子训练清单在两档预算间散列一致；12 格校准在开发测试评分前写入 `freeze_manifest.json`，无温度触界（0/12）；长度阈值边界命中 16 个 bin，距离偏移边界命中 2 个 bin。
- 四格均值（三种子平均）：AP 2B 0.2566（挖掘）/0.3130（池），5.9B 0.4297/0.4854；F1 2B 0.5140/0.5174，5.9B 0.6010/0.6220。
- 交互（配对 RNA、2,000 次 bootstrap）：D_AP = −0.0006 [−0.0149, 0.0135]（149 条）；D_F1 = +0.0175 [0.0006, 0.0350]（150 条）。两档预算预算差：AP +0.1731（挖掘）/+0.1725（池）；F1 +0.0870（挖掘）/+0.1045（池）。
- 独立复算：`python -B scripts/analyze_p2_84.py results/P2_84_budget_readout` 从 1,800 条逐序列预测重建四格均值、预算差和交互，数值与 `summary.json` 在 1e-12 内一致；输出 `data/p2_84_summary.json`、`data/p2_84_summary.csv`。交互图 `figures/Fig4_interaction.py` 生成 PDF/SVG/PNG。
- 结果文件 SHA256：`summary.json d9a7ae4770e20fb4b818c37b173940ef68800591c396252a6b20c03ce988eb15`；`per_sequence.csv 179151a89292cbacac8d7423e10853eb4bef2069cd6069032bb4e52f8abe2f69`；`freeze_manifest.json 6ee7a6caa154615fac2d43a216e15be271f3dde458a178185620fb200089cf90`；`training_log.csv 17bc6d228b11638ac00e1f0b97e979fc8931b43d716fe69bdf169f44d26c482b`。
- 脚本 SHA256：`p2_84_budget_readout.py 20aef6b0f0d7304aa863651d6ae87c17ba0c71ab44ce4d2bacc477f5c92d1019`（与 `training_log.csv` 的 `implementation_sha256` 一致）；`analyze_p2_84.py ad13aaec658f48fca1fe01037f2125ed8a9f8ffc768b107df50a65472c3053a0`。

### 证据边界

该面板 150 条仍全部来自旧 Parquet 的 `validation` split，属于历史开发面板；单预训练编码器种子、无家族/同源簇映射，区间仅描述开发面板上的 RNA 抽样敏感性。结果支持：更长的 2B→5.9B 预算在两读出臂均大幅提高候选 AP 与解码 F1；池内等量负例在两档预算下均优于挖掘负例。主指标排序交互接近零（区间跨零），不支持读出方式改变排序预算收益；次指标 F1 交互小且区间勉强不跨零，应在正文同时列出四格均值并谨慎解释。

### 提交状态

代码与结果已同步至 GitHub `Cunyu-Liu/RNA-scaling` 的 `p2/20261221/` 目录（见提交记录）。后续跨规模扩展 30M/300M/650M 见 `protocol/p2_85_cross_scale_addendum.md`。
