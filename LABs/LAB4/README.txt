LAB4：多智能体协作强化学习

正式要求见 lab4.pdf。3–4 人一组，已绑定成员可通过 OJ 页面提交；具体分组及提交状态以 OJ 页面为准。
OJ 提交、报告及训练复现包的截止时间均为 2027 年 1 月 4 日 06:00，与 HW4 一致。
OJ：https://oj.temaurinum.moe/lab4.html
报告与训练复现包：https://bb.ustc.edu.cn

在 Linux / WSL2 中从开发包根目录执行：
  conda env create -f environment.yml
  conda activate ai3002-lab4
  python -m pip install --no-deps git+https://github.com/bold-lab-ai/JaxMARL.git@200a9bd6df9217e7b30fc1e65337ad11c9de0f51
  python src/dev_run.py --map cramped_room --policy greedy --partner greedy --episodes 4 --output baseline-check.json

实现 src/submission.py 的 Agent 后：
  python src/dev_run.py --map cramped_room --policy submission --partner greedy --role 0 --episodes 16 --output role0.json
  python src/dev_run.py --map cramped_room --policy submission --partner greedy --role 1 --episodes 16 --output role1.json
  python src/dev_run.py --map generated:handoff --seed 73 --policy submission --partner self --episodes 16 --output new-map.json

每个 batch 元素是一条独立回合，请分别维护记忆与 RNG。训练方法和新增训练代码由小组决定。正式推理只提供 NumPy 2.2.6 / PyTorch 2.7.0 CPU；在 JAX 等框架中训练时请导出兼容参数。

OJ 上传 ZIP 根目录包含 submission.py 及推理依赖、模型权重，不要嵌套整个开发包。最大压缩与展开大小分别为 512 MiB，最多 2000 文件。网页自动分片上传。每组每天共同使用两次受理额度，具体规则见 PDF。

组内择优和组间排名统一使用综合平均订单 B。每组保留 B 最高的完整有效提交，组内同值保留较早提交；较差或失败的新提交不会覆盖最优结果。组间按 B 降序排名，同值并列。B = (2 × 同策略平均订单 + 3 × 陌生队友平均订单 + 2 × 新地图平均订单) / 7，各赛道先按角色、队友、地图和类别逐层平均。B 不随其他组的提交变化，不是百分制成绩。详细规则与示例见 PDF。

本开发包没有隐藏地图、隐藏种子或教师策略权重。公开地图与生成规则可以用于任意数量的训练；正式测试由教师独立运行。分组及提交状态以 OJ 页面为准。
