# AI3002 人工智能与机器学习基础：学生资料

本仓库发布中国科学技术大学 AI3002《人工智能与机器学习基础》2026 年秋季学期的学生版作业、实验材料与习题课讲义。

LAB0--LAB3 文档提供 Windows 与 macOS 的操作步骤；LAB4 使用固定版本的 JaxMARL 模拟器，推荐 Linux 或 Windows 的 WSL2，具体环境要求见各实验文档。

## 获取与更新

首次使用：

```bash
git clone https://github.com/Intelligent114/ALML_public.git
cd ALML_public
```

课程材料更新后，在仓库目录运行：

```bash
git pull
```

请将自己的作业答案和实验代码保存在单独的私有目录或私有仓库中，避免在拉取更新时产生冲突，也不要将解答公开上传。

## 当前材料

| 类型 | 编号 | 内容 | 主要文件 |
| --- | --- | --- | --- |
| 书面作业 | HW0 | 数学基础诊断 | [题目](HWs/HW0/hw0.pdf) · [公开版参考解答](HWs/HW0/hw0-solution.pdf) |
| 书面作业 | HW1 | 线性模型、正则化与性能评估 | `HWs/HW1/hw1.pdf` |
| 书面作业 | HW2 | 神经网络与反向传播 | [题目 PDF](HWs/HW2/hw2.pdf) · [TeX 源文件](HWs/HW2/hw2.tex) |
| 书面作业 | HW3 | 无监督表示、分类几何与模型复杂度 | [题目 PDF](HWs/HW3/hw3.pdf) · [TeX 源文件](HWs/HW3/hw3.tex) |
| 书面作业 | HW4 | 集成学习、搜索与序贯决策 | [题目 PDF](HWs/HW4/hw4.pdf) · [TeX 源文件](HWs/HW4/hw4.tex) |
| 实验 | LAB0 | Git、Conda、VS Code 与机器学习环境配置 | `LABs/LAB0/lab0.pdf`、`verify_env.py`、`environment.yml` |
| 实验 | LAB1 | 线性回归、梯度下降、联合调参与性能评估 | `LABs/LAB1/lab1.pdf`、`README.md`、`src/`、`environment.yml` |
| 实验 | LAB2 | 神经网络如何学习不同频率的信号 | [实验 PDF](LABs/LAB2/lab2.pdf) · [运行说明、代码与数据](LABs/LAB2/) |
| 实验 | LAB3 | 少量标签能否跨设备识别？ | [实验 PDF](LABs/LAB3/lab3.pdf) · [运行说明、代码与数据](LABs/LAB3/) |
| 大作业 | LAB4 | 多智能体协作强化学习 | [实验 PDF](LABs/LAB4/lab4.pdf) · [开发工具与运行说明](LABs/LAB4/) |
| 习题课 | TUT01 | 向量与矩阵的微分 | [讲义 PDF](Tutorials/TUT01/vector_matrix_differentials.pdf) |

第一次习题课时间为 **2026 年 9 月 25 日（周五）20:00（北京时间）**。安排见[课程网站习题课栏目](https://aiml.temaurinum.moe/tutorials/)。

后续作业、实验与习题课资料将按课程进度陆续加入。

## 目录结构

```text
ALML_public/
|-- HWs/
|   |-- HW0/
|   |   |-- hw0.pdf
|   |   |-- hw0.tex
|   |   |-- hw0-solution.pdf
|   |   `-- hw0-solution.tex
|   |-- HW1/
|   |   |-- hw1.pdf
|   |   |-- hw1.tex
|   |   `-- hw1.md
|   |-- HW2/
|   |   |-- hw2.pdf
|   |   `-- hw2.tex
|   |-- HW3/
|   |   |-- hw3.pdf
|   |   `-- hw3.tex
|   `-- HW4/
|       |-- hw4.pdf
|       `-- hw4.tex
|-- Tutorials/
|   `-- TUT01/
|       `-- vector_matrix_differentials.pdf
`-- LABs/
    |-- LAB0/
    |   |-- lab0.pdf
    |   |-- lab0.tex
    |   |-- environment.yml
    |   `-- verify_env.py
    |-- LAB1/
    |   |-- lab1.pdf
    |   |-- lab1.tex
    |   |-- lab1.md
    |   |-- README.md
    |   |-- environment.yml
    |   |-- requirements.txt
    |   |-- src/
    |   `-- data/dev.csv
    |-- LAB2/
    |   |-- lab2.pdf
    |   |-- lab2.tex
    |   |-- README.md
    |   |-- environment.yml
    |   |-- requirements.txt
    |   |-- src/
    |   `-- data/
    |-- LAB3/
    |   |-- lab3.pdf
    |   |-- lab3.tex
    |   |-- README.md
    |   |-- environment.yml
    |   |-- src/
    |   `-- data/
    `-- LAB4/
        |-- lab4.pdf
        |-- lab4.tex
        |-- README.txt
        |-- environment.yml
        |-- requirements-simulator.txt
        |-- src/
        |-- public-maps.json
        |-- NOTICE.txt
        `-- THIRD_PARTY_LICENSE_JAXMARL.txt
```

PDF 是正式发布版本；同时提供 TeX 源文件便于无障碍阅读、检索和报告排版参考。实验所需代码和环境文件位于对应 LAB 目录。

## LAB0 提交

1. 阅读 `LABs/LAB0/lab0.pdf`。
2. 使用 `environment.yml` 创建并激活 `ai3002` 环境。
3. 在 `LABs/LAB0` 目录运行 `verify_env.py`。
4. 将脚本生成的 64 位 SHA256 提交至 [TensorJudge 课程 OJ](https://oj.temaurinum.moe/) 中的 LAB0。

## HW1 与 LAB1 提交

- HW1：将 `学号-姓名-HW1.pdf` 上传至 [Blackboard](https://bb.ustc.edu.cn)。
- LAB1：将实验报告 `学号-姓名-LAB1.pdf` 上传至 [Blackboard](https://bb.ustc.edu.cn)，将 `submission.py` 单独上传至 [课程 OJ](https://oj.temaurinum.moe)，不接收其他文件。OJ 负责代码 40 分与最终性能 10 分，报告占 50 分。
- LAB1 须新建 `ai3002-lab1` 环境，具体任务与运行命令见 `LABs/LAB1/README.md` 和实验 PDF。
- HW1 与 LAB1 的截止时间均为 **2026 年 10 月 19 日 06:00（北京时间）**；LAB1 的报告与代码须在此时间前分别提交。提交入口以课程通知为准。

## HW2 提交

HW2 为个人书面作业，主题是神经网络与反向传播，满分 100 分。共五道大题、15 个小问；题目见 [HW2 学生版 PDF](HWs/HW2/hw2.pdf)。

截止时间为 **2026 年 11 月 23 日 06:00**。提交一个 PDF，命名为 `学号-姓名-HW2.pdf`，上传至 [Blackboard](https://bb.ustc.edu.cn)。按题号作答并保留必要步骤，文末说明 AI 使用情况并给出至少一项独立核验记录。

## LAB2 提交

LAB2 为个人实验，主题是神经网络如何学习不同频率的信号。截止时间为 **2026 年 11 月 23 日 06:00**。

OJ 再次提交最晚时间为 2026 年 11 月 30 日 06:00。首次提交在此后仍可进行。迟交按正式截止时间计算。

- 使用 `LABs/LAB2/environment.yml` 新建 `ai3002-lab2` 环境，CPU 即可；只修改 `src/submission.py`。完整任务和命令见 [LAB2 实验 PDF](LABs/LAB2/lab2.pdf) 与 [运行说明](LABs/LAB2/README.md)。
- 实验报告 `学号-姓名-LAB2.pdf` 上传至 [Blackboard](https://bb.ustc.edu.cn)，占 50 分。
- 单个 `submission.py` 上传至 [OJ 的 LAB2](https://oj.temaurinum.moe/labs/lab2-frequency-learning/)，代码占 40 分，最终性能占 10 分。不接收其他文件。

## HW3 与 LAB3 提交

截止时间均为 **2026 年 12 月 21 日 06:00**。

- HW3：将 `学号-姓名-HW3.pdf` 上传至 [Blackboard](https://bb.ustc.edu.cn)。
- LAB3：将报告 `学号-姓名-LAB3.pdf` 上传至 [Blackboard](https://bb.ustc.edu.cn)，占 50 分。将单个 `submission.py` 提交至 [OJ 的 LAB3](https://oj.temaurinum.moe/labs/lab3-cross-device-recognition/)，代码占 30 分，跨设备性能占 20 分。

## HW4 提交

HW4 为个人书面作业，主题是集成学习、搜索与序贯决策，满分 100 分。共五道大题、15 个小问；题目见 [HW4 学生版 PDF](HWs/HW4/hw4.pdf)。

截止时间为 **2027 年 1 月 4 日 06:00**。将答案合为一个 PDF，命名为 `学号-姓名-HW4.pdf`，上传至 [Blackboard](https://bb.ustc.edu.cn)。保留必要的计算或推导，文末说明 AI 使用情况。

## LAB4 提交

LAB4 为 **3--4 人一组**的强化学习大作业，主题是多智能体协作强化学习。截止时间为 **2027 年 1 月 4 日 06:00**，与 HW4 一致。

- 阅读 [LAB4 学生版 PDF](LABs/LAB4/lab4.pdf)，按[开发工具说明](LABs/LAB4/README.txt)创建 `ai3002-lab4` 环境；命令从 `LABs/LAB4` 目录执行。
- 在 [OJ 大作业页面](https://oj.temaurinum.moe/lab4.html)提交一个 ZIP，根目录包含 `submission.py`、推理所需权重及本组 Python 模块。
- 小组报告 PDF 与训练复现压缩包由一名代表上传 [Blackboard](https://bb.ustc.edu.cn)。
- **目前只发布材料，OJ 暂未开放提交。**收到分组名单并完成成员绑定后另行通知；每组每天共享两次受理额度。
- 榜单采用每组综合平均订单最高的一次完整有效提交，同值保留较早提交；后续较差或失败的提交不会覆盖最优结果。指标与排名规则见实验文档。

## 通过 GitHub Issues 提问

对作业题意、实验步骤、环境安装、代码框架或 OJ 使用有疑问时，请先搜索已有问题，然后通过 [GitHub Issues](https://github.com/Intelligent114/ALML_public/issues/new/choose) 发布。不要通过公开仓库以外的临时渠道重复提问；集中讨论便于其他同学检索，也便于教师和助教统一更新说明。

Issue 应注明 HW/LAB 编号、Windows 或 macOS、系统版本、CPU 架构、执行过的命令、完整错误文本和已经尝试的方法。错误信息优先使用代码块粘贴，不要只发无法检索的截图。

## 学术诚信与隐私

本仓库包含学生版题目、实验框架、已公开的参考解答和习题课讲义。HW0 参考解答已公开，供核对与复习使用；未公开的作业与实验参考答案、隐藏测试、评分器和教师备注不在本仓库中。请独立完成课程要求；不要公开传播自己的作业答案、实验实现或他人的提交。

GitHub Issue 是公开页面。不要发布真实学号、个人邮箱、验证码、密码、Cookie、SHA256 提交值、未公开答案或完整个人作业。需要处理账户信息时，只需在 Issue 中描述问题类型，教师或助教会说明后续安全渠道。

## 版权

除非具体文件另有说明，本仓库材料版权归课程教学团队所有。公开可见不等于授予复制、再发布或商业使用许可。
