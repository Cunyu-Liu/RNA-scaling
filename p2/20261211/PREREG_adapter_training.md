# Reciprocal adapter 训练臂预注册（设计稿，待用户显式授权）

版本：2026-12-11。**先决门已通过**：零点复现 PASS（COV trained 0.09573 vs 锚点 0.09572 diff 1.2e-5；v8 test150 K10 0.566825 逐位复现）。本训练臂属新方向，按 PREREG v1 停止规则需用户显式授权后启动。

## 假设
冻结 RNA-Sc-650M_s17 前向表征含可辨识伙伴依赖；仅训练低秩 reciprocal adapter + 边打分器，在固定 K10 候选池下改善伙伴识别，并产生单点破坏/补偿救援的对称响应。

## 设计（待冻结）
- 基座：RNA-Sc-650M_s17（sha256 零点已记录），冻结。
- 训练：低秩 reciprocal adapter（单层残差注入，层号 synthetic sanity 后冻结）+ 边打分器；种子 {17,29,43}。
- 数据：bpRNA_parsed.parquet（seed17 900/100/test150）+ archiveii.parquet（外部方向验证）。
- 候选池：K=10 top-K per-position 无序并集（P2.25 口径，含 G–U wobble）；所有臂同池。
- 选模：validation-only；test150 仅超参冻结后终评一次。
- 统计：sequence-bootstrap 2000 draws，配对差值 95% CI。

## 对照
frozen/no-adapter（零点）、explicit-C-only、random-pair、shuffled-partner、distance-only、composition-only、single-direction、oracle-pair、predicted-pair；full-finetune 仅作上限。

## 主要终点
1. test150 pair-F1 相对 frozen/no-adapter 提高（配对 CI 下界>0）。
2. 真 pair directional response accuracy + partner-conditioned KL 改善。
3. 补偿救援准确率 > 单点破坏，且显著优于 explicit-C-only/random/shuffled/single-direction。
4. ArchiveII 与新 family split 方向不反转。

## 失败解释（预登记）
synthetic-only 增益=机制上限非天然能力；方向响应升但 pair-F1 不升=瓶颈在全局匹配；pair-F1 升但救援不升=结构恢复未转化为反事实敏感性；explicit-C-only 打平=学习式 reciprocal 消息传递新增性不足。

## 算力与排队
adapter 训练轻-中 GPU（冻结基座+低秩 adapter），29874 可跑；与 Q6 重训练（29375）分泳道。

## 授权状态
**待用户显式授权**。零点先决门已通过；授权后冻结本协议、smoke、上卡。