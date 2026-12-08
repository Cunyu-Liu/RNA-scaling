# P2.28 统一 solver benchmark：同协议重测全部臂与组件消融

## 动机

历史 solver 臂（P2.15 S0–S2、P2.19 v2、P2.20 v3、P2.24 v7、P2.26 v8）的训练集大小、epoch 数、层选择与阈值选择位置互不一致：v2/v3 曾在 test150 上扫阈值，S0–S2 用 L15 单层且无 validation 选模，v7/v8 才引入 900/100 validation。跨臂差值因此无法归因到组件本身。P2.28 在统一冻结协议下重测全部臂，回答"同一冻结表征、同一数据、同一训练预算下，solver 各组件贡献多少"。本切片只做协议统一与归因测量，不设通过/失败门槛；不得据 test150 结果调参重跑。

## 冻结协议

- 数据：`bpRNA_parsed.parquet`；`random.Random(17)` 抽 1000 条 train，shuffle 后前 900 条 train、后 100 条 validation；test 为 `test[:150]`。与 v7/v8/v9 完全一致。序列编码、`MAXNT=256`、`len<8` 过滤复用 `p2_25.load_records`。
- 表征：冻结 RNA-Sc-650M s17；四层 average `[L//3, L//2, 2L//3, L-1]`；另缓存 L15 单层，仅供 v3−multilayer 消融。缓存 manifest 含编码器权重 checkpoint 的 sha256 与逐记录 split 签名，任何不匹配立即失败（fail-closed）。
- 所有新训练臂：同 900/100、同初始化种子 2801（构造前 `torch.manual_seed(2801)`，`random.Random(2801)` 控制 shuffle 与负采样）、同 3 epochs、AdamW lr=1e-3、weight_decay=0.01；按 validation BCE 选 best epoch。S0 为位置级两类交叉熵（与位置级 BCE 等价的伯努利损失），同样只在 validation 选 epoch。validation 负采样用独立固定种子 3801，每个 epoch 重置，保证跨 epoch 可比。
- DP/greedy 阈值网格 `{0.0, 0.5, 1.0, 1.5, 2.0, 2.5}`（沿用 v3 网格），只在 100 条 validation 上按 mean pair-F1 选；并列取 precision 更高者（复用 `p2_26.key`），再并列保留较小阈值。v3−threshold 按定义固定 0，不参与选择。
- v7/v8 为既有冻结臂：直接加载 P2.24 `jointmlp_best.pt` + `thrB` 与 P2.26 `selected_params`（两者原本就在同协议 validation 上选出），不重训、不重选；只在统一管线下重算 validation/test 指标。v7 test150 复现值与 P2.24 登记值偏差 >0.01 时整体失败。
- 全部臂的 best epoch、阈值、参数冻结并写入 `freeze_manifest.json` 之后，才对 test150 评估一次。`summary.json` 已存在则拒绝重跑；重跑必须换全新输出目录。freeze manifest 已存在且与当前冻结配置不一致时同样拒绝。

## 臂定义

| 臂 | scorer | 读出 | 组件/选择 |
| --- | --- | --- | --- |
| S0_linear_position_probe | Linear(d,2) 位置探针 | 构造性下界：预测配对位置之间所有 j−i≥4 的位置对全枚举（允许 crossing） | val CE 选 epoch；category=constructive_lower_bound，非可部署结构预测器，不参与可部署排名 |
| S1_bilinear_greedy | Bilinear(d)+distance embedding | mutual-best greedy（`p2_15.mutual_best`） | val BCE 选 epoch，val 选 greedy 阈值 |
| S2_bilinear_DP | 同 S1 共享 scorer | Nussinov DP | val 选 DP 阈值 |
| v2_xattn_hardcomp_DP | XAttn（`p2_19`） | 硬互补 mask（`comp_mask`）+ DP | 负采样限制在合法互补位置（3 负/正，同 p2_19）；val 选阈值 |
| v3_full | Bilinear | soft comp bonus=1.0（`p2_20.comp_bonus` 默认）+ 四层 average + distance prior + DP | val 选阈值 |
| v3_minus_softcomp | 同 v3 | 去掉 soft comp bonus | val 选阈值 |
| v3_minus_multilayer_L15 | L15 单层上单独训练的同构 Bilinear（同种子） | +bonus + DP | val 选阈值 |
| v3_minus_distance | BilinearNoDist（仅 W，无 distance embedding；W 初始化顺序与 full 一致，同种子下 W 相同） | +bonus + DP | val 选阈值 |
| v3_minus_threshold0 | 同 v3 | full 组件但 DP 阈值固定 0 | 不选阈值 |
| v7_jointmlp_armB_frozen | 既有 JointMLP | raw+0.5 soft bonus，mask(>thrB) 后 DP | thrB 冻结自 P2.24 |
| v8_calibrated_frozen | 既有 v7 scorer | P2.26 冻结温度/长度/距离校准 + top-10 候选池（`p2_25.candidate_pool`）+ DP | 参数冻结自 P2.26；主结果 K=10，不做 all-candidate 敏感性以免额外消耗 test |

共享 scorer 说明：统一协议下 S1/S2 与 v3 家族（avg4）使用同一个 bilinear scorer（同种子、同数据、同负采样，负例=4×正例、合法距离>3，与 p2_15/p2_20 一致），差异仅在读出与组件。因此 S2 与 v3−softcomp 在数学上完全相同，两行都报告并在 summary 中注明等价，保留梯子连续性。

Oracle：pred=true，pair-F1=1 by construction，单独标注于 `oracle_by_construction`，不与可部署方法混排、不参与排名。

## 指标

- 主指标 pair-F1（`p2_25.prf`，pred/true 均 `normalize_pairs`）；precision、recall。
- paired-position F1（正类位置 F1）与 pos_f1_macro（`p2_15.pos_f1`，配对/未配对宏平均）。
- sequence bootstrap 95% CI（`p2_25.bootstrap_ci`，2000 draws；每臂固定种子 2801+10×臂序号+指标偏移，臂序号按上表顺序）。

## 产物（`results/P2_28_solver_benchmark/`）

- `predictions.jsonl`：每臂每序列 arm/category/index/n/ids/true/pred/f1/precision/recall/paired_position_f1/pos_f1_macro；v8 另附 candidate 池。
- `summary.json`：协议、各臂训练曲线与 best epoch、阈值/参数与 val 阈值扫描、validation 与 test150 指标及 CI、可部署排名、oracle 单列、v7 复现核对、等价性说明。
- `provenance.json`：数据 parquet、编码器权重 checkpoint、v7 checkpoint、v7/v8 JSON、全部复用代码文件的 sha256；split 签名（逐记录 ids+pairs 哈希的聚合）；层、种子、epochs、每臂 best epoch 与阈值/参数；freeze manifest 哈希；设备与 torch 版本。
- 各新训练臂 checkpoint（`bilinear_avg4.pt`、`bilinear_l15.pt`、`bilinear_nodist.pt`、`xattn.pt`、`linear_probe.pt`）。
- `hidden_cache/`：avg4 与 L15 两套冻结表征缓存 + manifest（含编码器权重 sha256）。
- `freeze_manifest.json`：test 评估前的全臂冻结配置。

## 工程约束

- 复用而非复制：`p2_25`（load_records/collect_hidden/JointMLP/score_all/nussinov/prf/normalize_pairs/candidate_pool/bootstrap_ci）、`p2_26`（bonus_matrix/decision_matrix/key）、`p2_15`（mutual_best/pos_f1）、`p2_19_solver_v2_fast`（XAttn/comp_mask）、`p2_20`（Bilinear/comp_bonus）。DP、打分、校准决策不另写实现。
- GPU 强制 `cuda:0`：`GPUGuard.check` + `torch.cuda.is_available` + 每臂训练前与 test 前 `verify_cuda_alive`；任何 CPU fallback 立即失败。
- `--smoke`：小合成数据（CPU、独立输出目录）走完整同一管线，并自检三道 fail-closed 闸：summary 已存在拒绝重评 test、cache manifest 不匹配拒绝、freeze manifest 不匹配拒绝。smoke 拒绝写入真实 OUT，默认不运行。
- 本脚本仅 staged；不在本地或远端运行 GPU 实验，不上传 GitHub。

## 判定与边界

报告各消融臂相对 v3_full、v7、v8 的 test150 差值与 CI，供后续机制结论引用。本 benchmark 仍是冻结 650M 表征、bpRNA test150 协议的求解器方法学实验，不是通用结构预测 SOTA；任何后续改进必须另立预注册并在独立 validation 上选参，不得复用 test150 试错。

## Erratum（2026-12-08）：S1 greedy 合法距离 mask 缺失的确定性纠正

- 缺陷：`p2_28_solver_benchmark.py:decode_eff` 的 greedy 分支原直接调用 `p2_15.mutual_best(eff, threshold)`；`mutual_best` 只屏蔽对角线与下三角，不限制 j−i≥4，而 DP 分支经 `nussinov(min_loop=3)` 天然满足合法距离。独立校验发现正式结果中 S1_bilinear_greedy 在 test150 上共 98 个 j−i<4 的非法预测对，其余 10 臂均为 0。S1 的 validation 阈值扫描同样经该未加 mask 的 greedy 读出计算。
- 代码修复：greedy 分支在调用 `mutual_best` 前将 j−i<4 的位置置 −1e9（`np.where(legal, eff, -1e9)`，legal 为 j−i≥4），其余逻辑不变。该修复使 S1 与 S2/DP 家族在合法距离约束上对齐；今后新运行中 greedy 阈值选择亦经同一 masked 读出。
- 结果纠正（`p2_28_correct_s1.py`，由父代理在远端执行）：不重训、不重选阈值、不动 GPU 训练管线。加载 freeze manifest 中 S1 冻结阈值（1.0）、`bilinear_avg4.pt`（sha256 对 provenance 校验）、avg4 test hidden cache（manifest 校验）与同 split test records（逐记录签名对 freeze/provenance/cache manifest 三方校验），仅以合法距离 mask 重新解码 S1 greedy，重算 test150 五指标与 bootstrap CI（同种子公式 2801+10×臂序号+指标偏移，2000 draws）。
- 纠正范围：只替换 `predictions.jsonl` 中 S1 的 150 行与 `summary.json` 中 S1 的 test150 指标块及可部署排名；其他 10 臂的 predictions 行逐字节不变（逐臂 sha256 前后一致并写入 provenance），summary 其他臂块深比较不变。S1 的 validation 块与 `decision.threshold_sweep_val` 保留原值作为历史记录（按未 mask greedy 计算），阈值保持冻结值 1.0 不变，此点以本 erratum 与 provenance 元数据为准。
- 复现闸（fail-closed）：纠正前必须用未 mask 的旧 greedy 分支从缓存表征+冻结 checkpoint 精确复现全部 150 条已存 S1 预测，且旧指标/CI 与 summary 一致；任何不匹配立即拒绝写入。原 `predictions.jsonl`/`summary.json`/`provenance.json` 备份为 `*.pre_s1_correction.*`；provenance 追加 `s1_correction` 元数据（原因、纠正脚本与修复后 solver 脚本 sha256、旧/新 S1 F1、时间戳、未重训未改阈值声明、其他臂哈希不变证据）。已有备份或已有 `s1_correction` 时拒绝二次纠正。