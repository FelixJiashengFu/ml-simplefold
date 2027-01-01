<p>
  <picture><source media="(prefers-color-scheme: dark)" srcset="assets/g-head-dark.svg"><img src="assets/g-head-light.svg" width="880" alt="SimpleFold2: Efficient Biomolecular Co-folding with Transformers. By Yuyang Wang*, Rohit Dilip*, Joshua M. Susskind and Miguel Ángel Bautista. Correspondence: Yuyang Wang (yuyangw@apple.com) and Miguel Ángel Bautista (mbautistamartin@apple.com). *Joint first authors."></picture>
</p>

# SimpleFold2：用通用 Transformer 做生物分子共折叠<br/>SimpleFold2: Efficient Biomolecular Co-folding with Transformers

[![arXiv](https://img.shields.io/badge/arXiv-2612.08478-b31b1b.svg)](https://arxiv.org/abs/2612.08478)
[![DOI](https://img.shields.io/badge/DOI-10.48550%2FarXiv.2612.08478-blue.svg)](https://doi.org/10.48550/arXiv.2612.08478)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-SimpleFold2--3B-FFD21E.svg)](https://huggingface.co/apple/simplefold2_3b)
[![Code licence: MIT](https://img.shields.io/badge/code-MIT-green.svg)](LICENSE)
[![Model licence](https://img.shields.io/badge/model-Apple%20ML%20Research-lightgrey.svg)](LICENSE_MODEL)
[![Paper: CC BY 4.0](https://img.shields.io/badge/paper%20figures-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.8-EE4C2C.svg)](#gpu-上用-pytorch--gpu-with-pytorch)
[![MLX](https://img.shields.io/badge/MLX-0.32-black.svg)](#apple-silicon-上用-mlx--apple-silicon-with-mlx)

> **中英对照讲解版 · Bilingual explainer edition.** 本仓库是 [apple-aiml-research/ml-simplefold](https://github.com/apple-aiml-research/ml-simplefold) 的 fork。这份 README 把上游说明改写成中英对照的讲解：每一部分都配上论文与代码里的数学公式、论文图解和"论文说的 ↔ 代码做的"对照，上游原有的安装、使用、权重与引用说明全部保留并译成中文。
>
> 代码上只动了一处：按剖析结果修掉了置信度指标里一个随链数增长的热点，实测快 1.9–7.3 倍（[§17](#17-热点实测与为什么没有-rust--measured-hot-paths-and-why-there-is-no-rust)），并配了在 CPU 上逐位比对新旧实现的测试。
>
> **EN** · This is a fork of [apple-aiml-research/ml-simplefold](https://github.com/apple-aiml-research/ml-simplefold). This README rewrites the upstream one as a bilingual explainer: every part comes with the maths from the paper and the code, the paper's own figures, and a map from what the paper says to what the code does. The upstream installation, usage, weights and citation sections are kept in full, in both languages. One thing changed in the code: a hot path in the confidence metrics that grew with the number of chains, rewritten after profiling (1.9–7.3× faster) and covered by a test that compares it bit for bit with the previous implementation on CPU ([§17](#17-热点实测与为什么没有-rust--measured-hot-paths-and-why-there-is-no-rust)).
>
> 📖 **逐文件、逐组件的完整架构文档 · Full architecture walkthrough, file by file and component by component: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**

<a href="https://github.com/FelixJiashengFu/ml-simplefold#start-of-content" title="打开仓库后，点击右上角的 Star"><img src=".github/star-zh.svg" width="198" height="36" alt="给这个 Fork 点星 · ml-simplefold"></a>

每节先中文、后英文（**EN**）。式号（式 3.1、附录里的式 B.2 等）指论文自己的编号，代码写成 `文件::函数`。

**EN** · Each section is in Chinese first, then English (**EN**). Equation numbers (Eq. 3.1, or Eq. B.2 in the appendix) are the paper's own; code is cited as `file::function`.

## 目录 · Contents

1. [一分钟看懂 · In one minute](#1-一分钟看懂--in-one-minute)
2. [复合物怎么表示 · Representing a complex](#2-复合物怎么表示--representing-a-complex)
3. [流匹配目标 · The flow-matching objective](#3-流匹配目标--the-flow-matching-objective)
4. [架构 · The architecture](#4-架构--the-architecture)
5. [采样器 · The sampler](#5-采样器--the-sampler)
6. [置信度与排序分 · Confidence and ranking](#6-置信度与排序分--confidence-and-ranking)
7. [结果 · Results](#7-结果--results)
8. [论文 ↔ 代码对照 · Paper ↔ code map](#8-论文--代码对照--paper--code-map)
9. [安装 · Installation](#9-安装--installation)
10. [示例 · Example](#10-示例--example)
11. [模型卡 · Model card](#11-模型卡--model-card)
12. [推理 · Inference](#12-推理--inference)
13. [输入格式 · Input format](#13-输入格式--input-format)
14. [获取 MSA · Getting MSAs](#14-获取-msa--getting-msas)
15. [输出 · Outputs](#15-输出--outputs)
16. [置信度分数 · Confidence scores](#16-置信度分数--confidence-scores)
17. [热点实测与为什么没有 Rust · Measured hot paths, and why there is no Rust](#17-热点实测与为什么没有-rust--measured-hot-paths-and-why-there-is-no-rust)
18. [引用、致谢与许可 · Citation, acknowledgements and licence](#18-引用致谢与许可--citation-acknowledgements-and-licence)

---

## 1. 一分钟看懂 · In one minute

SimpleFold2 是一个**共折叠**（co-folding）模型：给定蛋白质序列，以及与之结合的蛋白质、核酸或小分子配体，一次性预测整个复合物的全原子三维结构。它用 PyTorch 在 GPU 上运行，也能用 MLX 原生运行在 Apple silicon 上。

它的赌注是：共折叠本质上就是一个条件生成问题，不需要 AlphaFold 系那套专用结构。所以它的生成器里**没有**成对表示、**没有**三角更新、**没有**深层 MSA 栈、**没有**模板栈、**没有**循环（recycling）、**没有**等变模块——每一层都是普通注意力或 MLP。序列信息由两个冻结的蛋白语言模型提供（ESMC-6B，以及把 MSA 当作上下文读入的 E1-600M），结构由一个流匹配解码器从噪声里积分出来。

代价与回报：成对表示带来的几何归纳偏置没了，在数据稀少的类别（抗体–抗原、蛋白–RNA）上落后；但主干的序列复杂度从三角操作的 $`O(L^3)`$ 降到普通注意力的 $`O(L^2)`$（$`L`$ 是 token 数，沿用论文的记号；后文的张量形状里记作 $`T`$），模型能直接放大到 3B，显存约为 AlphaFold 系的 $`0.3\times`$，1700 残基复合物快约 $`10\times`$，单张 H100 上能折叠 4,960 token 的复合物（600 步采样下 42 s／样本，46 GB，含语言模型）。

**EN** · SimpleFold2 predicts the all-atom 3-D structure of a whole complex — a protein together with other proteins, nucleic acids or small-molecule ligands — in one shot. It runs with PyTorch on GPUs and natively with MLX on Apple silicon. Its bet is that co-folding is a conditional generative problem that does not need AlphaFold's bespoke machinery, so its generator has **no** pair representation, **no** triangle updates, **no** deep MSA stack, **no** template stack, **no** recycling and **no** equivariant modules: every layer is ordinary attention or an MLP. Sequence information comes from two frozen protein language models (ESMC-6B, and E1-600M which reads the MSA in context); the structure is integrated out of noise by a flow-matching decoder. The trade: without the pair track's geometric prior it falls behind where data are scarce (antibody–antigen, protein–RNA), but the trunk's sequence scaling drops from the $`O(L^3)`$ of triangle operations to the $`O(L^2)`$ of ordinary attention ($`L`$ is the number of tokens, the paper's letter; later tensor shapes write it $`T`$), the model scales to 3B, memory is about $`0.3\times`$ that of AlphaFold-style models, it is roughly $`10\times`$ faster at 1700 residues, and it folds a 4,960-token complex on one H100 at 42 s per sample with 600 sampling steps, in 46 GB including the pLMs.

<p align="center"><img src="assets/fig1_overview.png" width="760" alt="SimpleFold2 overview: (a) 8RUC predicted on one H100, (b) Runs N' Poses and FoldBench results, (c) scaling from 155M to 3B, (d) wall-clock time against token count"></p>

*图源 / Source: Wang, Dilip, Susskind & Bautista, [arXiv:2612.08478](https://arxiv.org/abs/2612.08478), Figure 1, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), the file shipped in the upstream repository, not changed here.*

**上图怎么读。** (a) 单张 H100 上预测的 8RUC（4,960 token，600 步采样，TM 0.97）。(b) 两个基准（Runs N' Poses 与 FoldBench）上的对比：实心柱是模型用自己的置信度选出的样本，斜纹延伸是 25 个样本里的最优（oracle）。(c) 155M→3B 的模型放大在蛋白–配体上单调提升（24.0 → 42.9%；这是 FoldBench 上每个靶标 25 个样本的平均成功率，各规模都是在 70k 训练步时比较的（3B 的批大小是其余的两倍），所以与第 7 节最终模型 ranked 的 52.2% 不是同一个量）。(d) 不同 token 数下的墙钟时间，虚线段上的叉表示显存溢出后的估计值。

**EN · Reading the figure.** (a) 8RUC predicted on a single H100 (4,960 tokens, 600 sampling steps, TM 0.97). (b) Two benchmarks, Runs N' Poses and FoldBench: solid bars are the sample each model selects with its own confidence ranking, hatched extensions the best of 25 (oracle). (c) Scaling from 155M to 3B raises protein–ligand success monotonically (24.0 to 42.9%: FoldBench success rate averaged over 25 samples per target, all sizes compared at 70k training steps with the 3B at twice the batch size, so it is not the same quantity as the 52.2% ranked figure of the final model in §7). (d) Wall-clock against token count; crosses on a dotted segment denote OOM and estimated usage.

```mermaid
flowchart TD
    A["查询：<br/>序列 / CCD 码<br/>SMILES / 共价键<br/>query: sequences, CCD codes, SMILES, bonds"] --> B["搭无坐标结构 +<br/>特征化<br/>build + featurize (§2)"]
    B --> C["ESMC-6B<br/>每靶标一次<br/>E1-600M + MSA<br/>每 seed 一次<br/>ESMC-6B once per target; E1-600M + MSA once per seed"]
    C --> D["编码主干<br/>（与 t 无关，<br/>整条轨迹<br/>只跑一次）<br/>encoding trunk, independent of t, run once (§4)"]
    D --> E["流主干 +<br/>原子编解码器<br/>flow trunk, 200 steps (§4, §5)"]
    E -->|"速度 v_theta · velocity"| F["AF3 采样器一步<br/>one sampler step (§5)"]
    F --> E
    F --> G["mmCIF"]
    F -.-> H["可选：置信模块<br/>t=1 重跑主干<br/>optional: confidence module, trunk re-run at t=1 (§6)"]
    H --> I["排序分 · ranking score"]
```

---

## 2. 复合物怎么表示 · Representing a complex

模型看到的是两层：**token**（残基级）和**原子**。聚合物的一个残基是一个 token；配体和被"原子化"的残基里，每个原子各自是一个 token。

Token 级输入特征（`model/flow_transformer.py::_encoder_forward`），3B 模型下各维度为：

```math
\underbrace{5}_{\text{protein/rna/dna/ligand/atomized}}+\underbrace{32}_{\text{restype one-hot}}
+\underbrace{3840}_{\text{pLM}}+\underbrace{256}_{\text{键图拉普拉斯}}+\underbrace{4}_{\text{R/S 手性}}=4137
```

原子级输入特征（`_atom_flow_encoder_forward`）：

```math
\underbrace{768}_{\varphi(x_t)}+\underbrace{768}_{\varphi(\mathrm{ref\_pos})}+\underbrace{256}_{\varphi(\text{token idx})}
+\underbrace{128}_{\text{元素}}+\underbrace{256}_{\text{原子名}}+\underbrace{37}_{\text{广播的 token 特征}}+\underbrace{4}_{\text{电荷/掩码}}=2217
```

其中 $`\varphi`$ 是 Fourier 编码（`model/pos_embed.py::FourierEncoding`），每个输入轴独立地展开成一组正余弦：

```math
f_k=\exp\!\left(-\frac{k\log P}{K}\right),\qquad
\varphi(u)=\Big[\sin(u f_0),\dots,\sin(u f_{K-1}),\ \cos(u f_0),\dots,\cos(u f_{K-1})\Big]
```

坐标用 $`P=20`$、token 索引用 $`P=2000`$、时间用 $`P=10`$，都取 $`K=128`$ 个频带。

**配体的连接性**不走成对特征，而是走**键图拉普拉斯的特征向量**（`data/transforms.py::GraphLaplacian`）。对每个 entity 的键邻接 $`\mathrm{Adj}`$ 和度矩阵 $`\mathrm{Deg}`$，解广义特征问题并取最小的 256 个非零特征值对应的特征向量：

```math
\mathrm{Lap}\,\psi=\mu\,\big(\mathrm{Deg}+10^{-2}I\big)\,\psi,\qquad \mathrm{Lap}=\mathrm{Deg}-\mathrm{Adj},\qquad \text{取}\ \psi_2,\dots,\psi_{257},\ \text{再乘}\ \sqrt{n}
```

（$`n`$ 是该 entity 的图的节点数，即它的 token 数；$`10^{-2}I`$ 只加在右端的度矩阵上以免奇异，$`\mathrm{Lap}`$ 里的度不加；论文只写"eigendecompose the bond-graph Laplacian"。）

**链与对称性**不用成对偏置，而用**轴向 RoPE**（`pos_embed.py::NDimRoPE`）：每个注意力头的 64 维平分给 4 个位置轴，各轴用自己的底数做标准 1-D RoPE，再拼成一个复旋转向量乘到 q、k 上。残基主干的四个轴是 `(residue_index, entity_id, asym_id, sym_id)`，底数 `2000/10/10/10`；原子主干的四个轴是 `(ref_space_uid, x, y, z)`——**参考构象的连续坐标**，底数 `2000/20/20/20`。后面这套论文没有写（见 [ARCHITECTURE §8](docs/ARCHITECTURE.md#8-精读发现与勘误--careful-read-findings-and-errata)）。

**坐标尺度。** 原子坐标在进模型前除以 $`\sigma_{\text{data}}=16`$ Å，参考构象坐标除以 5 Å（`processor.py`）；输出再乘回去。

**EN** · The model sees two levels: residue-level **tokens** (one per polymer residue; one per atom for ligands and atomized residues) and **atoms**. Token features are 4137 channels for the 3B model (5 molecule-type flags, 32 restype one-hot, 3840 pLM, 256 Laplacian, 4 R/S chirality) and atom features 2217 (768 + 768 + 256 Fourier features of position, reference position and token index, plus 128 element one-hot, 256 atom name, 37 token features broadcast from the token and 4 charge/mask flags), built with Fourier encodings whose period is 20 for coordinates, 2000 for token indices and 10 for time, 128 bands each. Ligand connectivity is carried not by pair features but by the eigenvectors of the bond-graph Laplacian, solved per entity as the generalised problem $`\mathrm{Lap}\,\psi=\mu\,(\mathrm{Deg}+10^{-2}I)\,\psi`$ with $`10^{-2}I`$ added only to the degree matrix on the right, to keep it non-singular (the degrees inside $`\mathrm{Lap}`$ are plain), keeping eigenvectors 2…257 (the 256 smallest non-zero eigenvalues) scaled by $`\sqrt n`$, where $`n`$ is the number of tokens in the entity's graph; the paper only says to eigendecompose the bond-graph Laplacian. Chain and symmetry identity is carried by axial RoPE rather than pair biases: four axes per head (its 64 dims split evenly, each axis a standard 1-D RoPE at its own base, the four combined into one complex rotation of q and k), `(residue_index, entity_id, asym_id, sym_id)` with bases 2000/10/10/10 in the residue trunks, and `(ref_space_uid, x, y, z)` of the reference conformer with bases 2000/20/20/20 in the atom trunks — the second set is in the code only. Coordinates are divided by $`\sigma_{\text{data}}=16`$ Å and reference coordinates by 5 Å on the way in, and the output is multiplied back.

---

## 3. 流匹配目标 · The flow-matching objective

在噪声 $`\varepsilon\sim\mathcal N(0,I)`$ 与真实结构 $`x_1`$ 之间走直线，网络学瞬时速度：

```math
x_t=t\,x_1+(1-t)\,\varepsilon,\qquad v^\star_t=x_1-\varepsilon,\qquad
v_\theta(x_t,c,t)\approx\mathbb E\big[x_1-\varepsilon\mid x_t,t\big]
```

$`t=1`$ 是干净结构、$`t=0`$ 是纯噪声；$`c`$ 是条件（序列、MSA、配体图等）。

训练目标是两项之和（论文式 3.1 与 3.2）。流匹配项（式 3.1）在重原子上回归，$`N_a`$ 是归一化用的原子计数——论文没有显式定义它，按上下文即重原子数：

```math
\ell_{\mathrm{FM}}=\mathbb E_{x,c,\varepsilon,t}\left[\frac{w(t)}{N_a}\big\lVert v_\theta(x_t,c,t)-v^\star_t\big\rVert^2\right],
\qquad w(t)=t^2+(1-t)^2
```

```math
\ell_{\mathrm{lDDT}}=\mathbb E\left[1-\frac{\sum_{i\neq j}\mathbb 1(\delta_{ij}<C_{ij})\,\overline{\mathrm{sigmoid}}\big(\lvert\delta_{ij}-\hat\delta_{ij}\rvert\big)}{\sum_{i\neq j}\mathbb 1(\delta_{ij}<C_{ij})}\right],\qquad
\ell=\ell_{\mathrm{FM}}+\ell_{\mathrm{lDDT}}
```

两处共折叠特有的改动：$`w(t)`$ 把各噪声水平的速度 MSE 归一到 $`O(1)`$，否则高噪声端会主导梯度；回归目标 $`v^\star_t`$ 是对**加权 Kabsch 对齐后**的真值算的（先做一步估计 $`\hat x=x_t+(1-t)v_\theta`$，把真值对齐到它上面），从而扣掉误差里的整体刚体运动。$`\overline{\mathrm{sigmoid}}(\cdot)`$ 是 0.5／1／2／4 Å 四个阈值上 sigmoid 的平均，即 $`\tfrac14\sum_\xi\mathrm{sigmoid}(\xi-\cdot)`$（$`\xi`$ 依次取这四个阈值），误差越小得分越高（论文式 3.2 把这个平均记作 $`\sigma(\cdot)`$，正文只说它是这四个阈值上 sigmoid 的平均，没有给出具体式子，这里取 AlphaFold3 平滑 lDDT 的形式，并改记以免与噪声水平 $`\sigma`$ 撞号）；邻居截断 $`C_{ij}`$ 对含核酸的原子对是 30 Å，其余 15 Å（核酸局部比蛋白质核心稀疏）。

训练时间步取自一个**混合分布**：以 0.98 的概率抽 logit-normal，其 logit 均值 $`m=1.2`$、logit 标准差 $`s=1.5`$（即 $`\mathcal{LN}(m,s^2)`$），以 0.02 的概率抽 $`\mathcal U(0,1)`$，把容量压向干净端。

> ⚠️ **本仓库是纯推理发行版，上面三个式子在代码里没有实现**（`grep -rniE "loss|backward\(|optimizer" simplefold2` 为空）。它们按论文原文抄录，无法与代码对拍。
>
> ⚠️ **EN** · **This repository is an inference-only release and implements none of the three formulas above** (a grep for a loss, a backward pass or an optimizer returns nothing). They are reproduced from the paper and cannot be checked against code here.

**自条件**（self-conditioning）。每步把模型自己的干净估计 $`\hat x=x_t+(1-t)v_\theta`$ 喂回去：只取每个 token 代表原子的一个坐标，用同一套 Fourier 编码后拼到进入流主干的 token 隐状态上。训练时 90% 的步用它、10% 用空输入；推理时免费——上一积分步的去噪输出正是下一步的估计，只有第一步用空输入。代码里还多做了一步：喂回去之前先按掩码**去心**。

**EN** · The training objective is the sum of two terms, a flow-matching term (the paper's Eq. 3.1) and a smooth lDDT term (Eq. 3.2). Training interpolates linearly between noise ($`t=0`$) and data ($`t=1`$, the clean structure) and regresses the velocity, with a timestep weight that normalises the velocity MSE to $`O(1)`$ at every noise level, so that the high-noise end does not dominate the gradient, and a regression target taken against a weighted-Kabsch-aligned ground truth (aligned to the model's one-step estimate of the clean structure), which removes the global rigid motion. The paper does not define $`N_a`$; in context it is the number of heavy atoms the term regresses over. The smooth lDDT term averages four sigmoids at 0.5, 1, 2 and 4 Å (Eq. 3.2 writes that average $`\sigma(\cdot)`$ and says only that it averages four sigmoids at those thresholds, without giving the formula, which here, as in AlphaFold3's smooth lDDT, is $`\tfrac14\sum_\xi\mathrm{sigmoid}(\xi-\cdot)`$ with $`\xi`$ running over the four thresholds, so a smaller error scores higher; it is written $`\overline{\mathrm{sigmoid}}(\cdot)`$ here so that it does not clash with the noise level $`\sigma`$), with a 30 Å neighbour cutoff for nucleic-acid pairs against 15 Å elsewhere, because nucleic acids are locally sparser than protein cores. Timesteps come from a mixture: with probability 0.98 a logit-normal with logit mean $`m=1.2`$ and logit standard deviation $`s=1.5`$, uniform otherwise (probability 0.02), which shifts capacity towards the clean end. Self-conditioning feeds the model its own clean estimate, one coordinate per token, Fourier-embedded and concatenated onto the token latent; in training it is used on 90% of the steps and replaced by an empty input on the other 10%; at inference it is free, since one step's denoised output is the next step's estimate, and only the first step uses the empty input. The code additionally centres that estimate before feeding it back.

---

## 4. 架构 · The architecture

![SimpleFold2 architecture](docs/figures/fig2_architecture.png)

*图源 / Source: Wang, Dilip, Susskind & Bautista, [arXiv:2612.08478](https://arxiv.org/abs/2612.08478), Figure 2, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), cropped.*

分成一个**编码器**和一个**流匹配解码器**。编码器与 $`t`$ 无关，所以整条 200 步的采样轨迹只跑一次；解码器通过 adaLN 吃 $`t`$，每步都跑。

**语言模型与层混合。** 两个冻结模型的**每一层**隐藏状态都交给模型，由一个学出来的 softmax 权重混合；融合时每个模型的结果先各自 RMS 归一化，再沿通道拼接（`flow_transformer.py::_combine_esm_layers`）：

```math
e^{(\kappa)}=\mathrm{RMSNorm}\!\left(\sum_{l=1}^{n^{(\kappa)}_{\text{lay}}}\mathrm{softmax}\big(\mathrm{logit}^{(\kappa)}\big)_l\,h^{(\kappa)}_l\right),\qquad
\mathrm{esm\_s}=\big[e^{(1)};e^{(2)}\big]
```

E1-600M 给 1280 维 × 31 层，ESMC-6B 给 2560 维 × 81 层，拼起来 3840 维。

**条件方式：通道拼接而不是交叉注意力。** 原子编码器的输出按 token 做均值池化，与编码器隐状态沿通道拼接后投影回去：

```math
h^{\text{flow}}=\mathrm{Linear}\Big(\big[\,\mathrm{pool}(h^{\text{atom}})\;;\;h^{\text{enc}}\,\big]\Big)\in\mathbb R^{T\times 2048}
```

论文表 2b 的消融显示这比"用成对偏置但不做三角更新"更好，而且更省显存。

**块。** 残基编码主干用无条件的 pre-norm Transformer 块；流主干与原子编解码器用 adaLN-Zero 的 DiT 块：

```math
\begin{gathered}
h\mathrel{+}=\mathrm{gate}_1(\mathrm{emb})\odot \mathrm{Attn}\big(\mathrm{LN}(h)\,(1+\mathrm{scale}_1(\mathrm{emb}))+\mathrm{shift}_1(\mathrm{emb})\big)\\
h\mathrel{+}=\mathrm{gate}_2(\mathrm{emb})\odot \mathrm{SwiGLU}\big(\mathrm{LN}(h)\,(1+\mathrm{scale}_2(\mathrm{emb}))+\mathrm{shift}_2(\mathrm{emb})\big)
\end{gathered}
```

条件向量 $`\mathrm{emb}`$ 是 $`\varphi(t)`$ 经无偏置的 Linear 和 LayerNorm 投到 2048 维的向量（六个发布配置全部还加上 $`\mathrm{LN}(\mathrm{Linear}(\log T))`$ 的长度条件（无偏置 Linear 后接 LayerNorm），论文未提）。注意力用 QK-RMSNorm；SwiGLU 的实际宽度是 $`4\cdot\mathrm{hidden}\cdot\tfrac23`$ 向上取整到 256 的倍数，所以 3B 的 FFN 隐藏维是 **5632** 而非 8192。

**原子主干的局部注意力。** 32 个查询为一块，共享一个 128 键的窗口（`trunks.py::create_local_attn_bias`），与 AlphaFold3 的 `n_queries=32 / n_keys=128` 一致。默认用 FlexAttention 内核，`--atom-attention sdpa` 可换成不需要 C 编译器但更耗显存的实现。

**模型阶梯**（论文表 3，已与 `configs/*.yaml` 逐项核对）：

| | S (155M) | M (411M) | L (856M) | XL (3.3B) |
|---|---|---|---|---|
| token 维 / 头数 · token dim / heads | 768 / 12 | 1024 / 16 | 1280 / 20 | 2048 / 32 |
| 原子维 / 头数 · atom dim / heads | 256 / 4 | 384 / 6 | 512 / 8 | 768 / 12 |
| 编码主干 / 流主干 块数 · encoding / flow blocks | 8 / 8 | 12 / 12 | 16 / 16 | 20 / 28 |
| 原子编码器 / 解码器 块数 · atom enc / dec blocks | 2 / 2 | 2 / 3 | 2 / 4 | 2 / 6 |

**EN** · An encoder independent of $`t`$, run once for a whole trajectory, and a flow-matching decoder conditioned on $`t`$ through adaLN, run at every step. Every layer of each frozen pLM is exposed and mixed by a learned softmax weight, each model's mix RMS-normalised before the concatenation (1280×31 from E1, 2560×81 from ESMC, 3840 channels in all). Conditioning is in-channel concatenation rather than cross-attention, which the paper's Table 2b shows beats pair biasing without triangle updates while using less memory. The encoding trunk uses unconditioned pre-norm blocks; the flow trunk and atom trunks use adaLN-Zero DiT blocks with QK-RMSNorm, conditioned on $`\mathrm{emb}`$, which is $`\varphi(t)`$ after a bias-free Linear and a LayerNorm to 2048 channels, plus a $`\mathrm{LN}(\mathrm{Linear}(\log T))`$ length-conditioning term (a bias-free linear layer followed by LayerNorm) that all six released configs enable and the paper does not mention, and the SwiGLU width is $`4\cdot\mathrm{hidden}\cdot 2/3`$ rounded up to a multiple of 256 — 5632 for the 3B model, not 8192. The atom trunks use block-local attention, 32 queries sharing a 128-key window, as in AlphaFold3; the default kernel is FlexAttention, and `--atom-attention sdpa` swaps in an implementation that needs no C compiler but uses more memory. The model ladder (the paper's Table 3) was checked against `configs/*.yaml` entry by entry.

---

## 5. 采样器 · The sampler

推理用 AlphaFold3 的 EDM 采样器（Algorithm 18），但驱动它的是流匹配的速度场。噪声阶梯是 Karras 梯子，单位是 $`\sigma_{\text{data}}=16`$ Å 的倍数（`model/sampler.py::karras_sigmas`）：

```math
\sigma_i=\left(\sigma_{\max}^{1/\rho}+\frac{i}{N}\Big(\sigma_{\min}^{1/\rho}-\sigma_{\max}^{1/\rho}\Big)\right)^{\!\rho},
\qquad \sigma_N\equiv 0
```

默认 $`N=200`$、$`\sigma_{\max}=160`$、$`\sigma_{\min}=4\times10^{-4}`$、$`\rho=7`$。注意 $`\sigma_{\max}`$ 是**比值**，所以初始噪声标准差是 $`160\times16=2560`$ Å。

**速度场怎么当成 EDM 去噪器用。** 方差爆炸态 $`x\approx x_1+\sigma\varepsilon`$ 与流插值之间有精确换元：

```math
t=\frac{1}{1+\sigma},\qquad y=t\,x,\qquad D(x;\sigma)=y+(1-t)\,v_\theta(y,t)
```

因为 $`t\,x=\dfrac{x_1+\sigma\varepsilon}{1+\sigma}=t\,x_1+(1-t)\,\varepsilon`$。于是网络**永远只在尺度为 1 的 $`y`$ 上求值**，即便 $`\sigma=160`$ 也不会数值爆炸。

**一步更新：**

```math
\begin{gathered}
x\leftarrow\mathrm{centre}(x),\qquad
\gamma_i=\gamma_0\,\mathbb 1\big[\sigma_{i+1}>\gamma_{\min}/\sigma_{\text{data}}\big],\qquad
\hat\sigma_i=(1+\gamma_i)\,\sigma_i\\[2pt]
\tilde x_i=x+\lambda\sqrt{\hat\sigma_i^2-\sigma_i^2}\,\varepsilon_i,\qquad
x_{i+1}=\tilde x_i+\eta\,(\sigma_{i+1}-\hat\sigma_i)\,\frac{\tilde x_i-D(\tilde x_i;\hat\sigma_i)}{\hat\sigma_i}
\end{gathered}
```

默认 $`\gamma_0=0.8`$、$`\gamma_{\min}=1`$ Å、噪声尺度 $`\lambda=1.003`$、步长尺度 $`\eta=1.5`$。两个容易看漏的细节：churn 的开关看的是**下一级** $`\sigma_{i+1}`$（AF3／Protenix 的写法），所以每条轨迹的尾段是确定性的；churn 噪声**无条件**采样，即使 $`\gamma=0`$ 也抽，这样 RNG 流与 seed 的可复现性不受影响。

**EN** · Inference uses AlphaFold3's EDM sampler driven by the flow velocity. The noise ladder is the Karras ladder in multiples of $`\sigma_{\text{data}}=16`$ Å (Algorithm 18 of AlphaFold3) with defaults $`N=200`$, $`\sigma_{\max}=160`$, $`\sigma_{\min}=4\times10^{-4}`$ and $`\rho=7`$, where $`\sigma_{\max}=160`$ is a **ratio** to $`\sigma_{\text{data}}`$, so the initial noise is 2560 Å. The churn defaults are $`\gamma_0=0.8`$, $`\gamma_{\min}=1`$ Å and noise scale $`\lambda=1.003`$, with step scale $`\eta=1.5`$. The change of variables above is exact — $`t\,x=t\,x_1+(1-t)\varepsilon`$ — so the network is only ever evaluated on unit-scale $`y`$. The churn gate reads the **next** sigma (as AF3 and Protenix do), so the tail of every trajectory is deterministic, and the churn noise is drawn unconditionally, even when churn is off, so that the RNG stream, and therefore the seed, is reproducible either way.

![Integrator ablation](docs/figures/fig10_integrator.png)

*图源 / Source: Wang, Dilip, Susskind & Bautista, [arXiv:2612.08478](https://arxiv.org/abs/2612.08478), Figure 10, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), cropped.*

论文比较了混合 SDE、纯 ODE、低温 ODE 和 AF3 积分器：AF3 的在大多数类别上并列最好或更好，所以成了默认。低温 ODE（论文式 B.3，那里把放大倍数也记作 `w`，这里改记 $`\zeta`$ 以免与时间步权重 $`w(t)`$ 撞号）用 $`\tilde v=\zeta\,v_\theta-\tfrac{\zeta-1}{t}x`$ 把分数放大；论文说它几乎复现混合 SDE 的全部表现（但仍不如 AF3 积分器），并把它列为函数调用次数是瓶颈时的一个方向（ODE 可以配加速求解器），但**本仓库没有实现**它。

**EN** · The paper compares a mixed SDE, a plain ODE, a low-temperature ODE and the AF3 integrator; the AF3 one matches or beats the rest on most categories and is the default. The low-temperature ODE rescales the score as $`\tilde v=\zeta\,v_\theta-\frac{\zeta-1}{t}x`$ (Eq. B.3 also calls the scale `w`; renamed here so it does not clash with the timestep weight $`w(t)`$) and, the paper says, recovers essentially all of the mixed-SDE performance (while still trailing the AF3 integrator); it offers it as a direction for when the number of function calls is the bottleneck, since an ODE can use accelerated solvers. It **is not implemented in this repository**.

---

## 6. 置信度与排序分 · Confidence and ranking

主干没有成对轨道，所以置信头自己造一个 rank-64 的（`confidence/head.py`）：

```math
z_{ij}=A\,h^{\text{head}}_i+B\,h^{\text{head}}_j+W\,\mathrm{onehot}\big(\mathrm{bin}\lVert r_i-r_j\rVert\big)\ \in\mathbb R^{T\times T\times 64}
```

$`h^{\text{head}}`$ 来自编码主干隐状态（裁剪到 $`\pm512`$ 后 LayerNorm）与 $`t=1`$ 时流主干隐状态的拼接投影；距离分箱 3.25–52.0 Å、步长 1.25 Å，$`r_i`$ 是 token $`i`$ 的代表原子的预测位置。然后 4 个块，每块做：成对偏置的 token 注意力 → 外和更新 $`z`$ → 两次三角乘性更新 → 成对过渡。三角乘性更新即 AlphaFold2 的 Algorithm 11/12：

```math
\begin{gathered}
\bar z=\mathrm{LN}(z),\qquad \alpha=\mathrm{sigmoid}(G_\alpha\bar z)\odot V_\alpha\bar z,\qquad \beta=\mathrm{sigmoid}(G_\beta\bar z)\odot V_\beta\bar z\\
z_{ij}\mathrel{+}=\mathrm{sigmoid}(G_o\bar z_{ij})\odot V_o\,\mathrm{LN}\!\Big(\sum_q \alpha_{iq}\odot\beta_{jq}\Big)
\end{gathered}
```

输出 pAE、pDE、distogram 与逐原子 pLDDT（论文还列出一个 resolved mask 输出，发布的头没有它）。

**排序指标**（`confidence/metrics.py`）。pTM／ipTM 用 TM 分的标准归一化：

```math
d_0(n)=1.24\big(\max(n,19)-15\big)^{1/3}-1.8,\qquad \mathrm{tm}_b=\frac{1}{1+(d_b/d_0)^2}
```

```math
\mathrm{pTM}=\max_{i\in F}\ \frac{1}{\lvert F\rvert}\sum_{j\in F}\sum_b p_{ij}(b)\,\mathrm{tm}_b
```

其中 $`n`$ 是被打分的 token 数（整个复合物；按链或链对计算时是那条链或那一对链的 token 数），$`p_{ij}(b)`$ 是以 token $`i`$ 为参考帧时，token $`j`$ 的 PAE 落在第 $`b`$ 个 bin 的预测概率，$`d_b`$ 是该 bin 的中心距离，$`F`$ 是有 frame 的 token 的集合。ipTM 把内层求和限制到不同链的 token。AlphaFold3 的排序分：

```math
\mathrm{ranking\_score}=0.8\,\mathrm{ipTM}+0.2\,\mathrm{pTM}+0.5\,\mathrm{fraction\_disordered}-100\cdot\mathbb 1[\text{clash}]
```

全局 pDE 与 Boltz-2 的界面加权指标：

```math
\mathrm{gPDE}=\frac{\sum_{ij}\mathrm{contact}_{ij}\,\mathrm{pde}_{ij}}{\sum_{ij}\mathrm{contact}_{ij}},\qquad
\mathrm{complex\_ipLDDT}=\frac{\sum_a \omega_{\tau(a)}\,\mathrm{pLDDT}_a}{\sum_a \omega_{\tau(a)}}
```

$`\tau(a)`$ 是原子 $`a`$ 所在的 token；token 权重 $`\omega`$：配体 20、界面（与别链 token 距离 < 8 Å）10、其余 1，配体优先。冲突判定沿用 AlphaFold3：某对聚合物链之间有超过 100 对原子距离小于 1.1 Å，或占较小链的一半以上。

只有一条链有 frame 时，$`0.8\,\mathrm{ipTM}+0.2\,\mathrm{pTM}`$ 这一项换成 pTM，但 disorder 与 clash 两项仍然照加（`compute_ranking_score`）。

**论文报告结果时用的排序规则并不是上面这一个。** 上式是 AlphaFold3 的完整排序分，也是本仓库 `compute_ranking_score` 实现的那个；而论文各表各图里的 ranked 数字用的是：FoldBench 界面用 $`0.8\,\mathrm{ipTM}+0.2\,\mathrm{pTM}`$、蛋白–配体用 $`-\mathrm{ipDE}`$、单体用 pLDDT（§4.3），Runs N' Poses 用配体–蛋白的链对 ipTM（§4.2）。

论文坦承置信模块不是工作重点、可能次优。在推理时间缩放实验里（Runs N' Poses 中口袋相似度低于 40 的最难子集，256 个独立 seed，100 步而非默认 200 步采样），用 ESMFold2 的置信头给同样的 SimpleFold2 样本排序，ranked 成功率从 33.2% 升到 36.4%；FoldBench 蛋白–DNA 上从 72.3% 升到 76.0%。注意这些是 256 个 seed 下的数字（Runs N' Poses 取最难子集，蛋白–DNA 取 FoldBench 的蛋白–DNA 靶标），与全量 Runs N' Poses 的 68.3% 不是一回事。

**EN** · Because the trunk has no pair track, the head builds its own rank-64 one from an outer sum of the trunk latents (the encoding-trunk latent clipped to $`\pm512`$ and layer-normalised, concatenated with the flow-trunk latent at $`t=1`$) plus a binned embedding of the distance between the predicted representative-atom positions $`r_i`$ and $`r_j`$ of two tokens (3.25 to 52.0 Å in 1.25 Å steps), then runs four blocks of pair-biased token attention, an outer-sum pair update, outgoing and incoming triangle multiplicative updates (AlphaFold2's Algorithms 11 and 12), and a pair transition; it outputs pAE, pDE, a distogram and per-atom pLDDT (the paper also lists a resolved-mask output, which the released head does not have). pTM and ipTM use the standard TM normalisation, where $`n`$ is the number of tokens being scored (the whole complex, or one chain or chain pair when scored per chain or pair), $`p_{ij}(b)`$ is the predicted probability that the PAE of token $`j`$, seen from token $`i`$'s frame, falls in bin $`b`$, $`d_b`$ is the centre distance of that bin and $`F`$ the set of tokens that have a frame, ipTM restricting the inner sum to other chains; the ranking score is AlphaFold3's, and when only one chain has a frame pTM replaces the ipTM/pTM mix while the disorder and clash terms still apply. Besides the ranking score, the outputs give a contact-weighted global pDE (gPDE) and Boltz-2's interface-weighted complex ipLDDT, which weights each atom $`a`$ by $`\omega_{\tau(a)}`$, with $`\tau(a)`$ the token of atom $`a`$: 20 for ligand tokens, 10 for tokens within 8 Å of another chain and 1 otherwise, the ligand weight taking precedence. The clash rule is AlphaFold3's: more than 100 atom pairs under 1.1 Å between two polymer chains, or more than half of the smaller chain. **The rules the paper ranked its reported results with are not this one**: FoldBench interfaces use $`0.8\,\mathrm{ipTM}+0.2\,\mathrm{pTM}`$, protein–ligand uses $`-\mathrm{ipDE}`$ and monomers use pLDDT (§4.3), while Runs N' Poses uses ligand–protein chain-pair ipTM (§4.2). The paper admits that this module was not the focus of the work and may be suboptimal: in the inference-time-scaling experiment — the hardest Runs N' Poses subset (pocket similarity below 40), 256 independent seeds and 100 sampling steps rather than the default 200 — ranking the same SimpleFold2 samples with ESMFold2's confidence head raises ranked success from 33.2% to 36.4%, and from 72.3% to 76.0% on FoldBench protein–DNA. Those are 256-seed figures (the hardest Runs N' Poses subset, and the FoldBench protein–DNA targets), not figures for the full Runs N' Poses set, where the ranked rate is 68.3%.

---

## 7. 结果 · Results

![FoldBench and Runs N' Poses](docs/figures/fig3_results.png)

*图源 / Source: Wang, Dilip, Susskind & Bautista, [arXiv:2612.08478](https://arxiv.org/abs/2612.08478), Figure 3, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), cropped.*

| 基准 · benchmark | SimpleFold2 | 对比 · for comparison |
|---|---|---|
| Runs N' Poses，ranked | 68.3% | AlphaFold3 69.7%，ESMFold2 67.7%（由论文给出的差距推算：AlphaFold3 比 SimpleFold2 高 1.4 点，ESMFold2 低 0.6 点）；OpenFold3-p2、Boltz-1x、Chai-1、Boltz-1、Protenix-v1 落后 5.0–9.2 点 · AlphaFold3 69.7%, ESMFold2 67.7% (derived from the gaps the paper gives: AlphaFold3 1.4 points above SimpleFold2, ESMFold2 0.6 below); OpenFold3-p2, Boltz-1x, Chai-1, Boltz-1 and Protenix-v1 trail by 5.0–9.2 points |
| Runs N' Poses，oracle (25 样本 · samples) | **79.1%**（全场最高 · highest of all） | AlphaFold3 77.7%，ESMFold2 77.4%，OpenFold3-p2 76.2% |
| Runs N' Poses，最低四个相似度箱 · lowest four similarity bins | 37.6% | AlphaFold3 37.1%，ESMFold2 40.6% |
| FoldBench 蛋白–配体界面 · protein–ligand interface | 52.2% | 高于 Boltz-1 50.0%、Chai-1 44.9%（论文点名）；低于 AlphaFold3、OpenFold3-p2、Protenix-v1，约 56–59%（读自图 3b） · ahead of Boltz-1 50.0% and Chai-1 44.9% (named in the paper); behind AlphaFold3, OpenFold3-p2 and Protenix-v1 at about 56–59% (read off Fig. 3b) |
| FoldBench 蛋白–多肽界面 · protein–peptide interface | 76.5% | 高于 OpenFold3-p2 73.8%（论文点名）；低于 ESMFold2、Protenix-v1、Boltz-1、AlphaFold3，约 78–90%（读自图 3b） · ahead of OpenFold3-p2 73.8% (named in the paper); behind ESMFold2, Protenix-v1, Boltz-1 and AlphaFold3 at about 78–90% (read off Fig. 3b) |
| FoldBench 蛋白–DNA 界面 · protein–DNA interface | 68.9% | ESMFold2-MSA 与 OpenFold3-p2 均 73.7%，图 3b 里其余基线约 73–82%（读自图） · ESMFold2-MSA and OpenFold3-p2 both 73.7%, the other baselines about 73–82% (read off Fig. 3b) |
| FoldBench 蛋白–蛋白界面 · protein–protein interface | 约 60%（读自图 3b，正文没有给数字） · about 60% (read off Fig. 3b; the text gives no number) | 低于图 3b 里其余所有基线，约 68–75%（读自图） · below every other baseline in Fig. 3b, about 68–75% (read off the figure) |
| FoldBench 单体 lDDT（蛋白/DNA/RNA）· monomer lDDT (protein/DNA/RNA) | 0.84 / 0.547 / 0.543 | DNA 上优于 AlphaFold3 与 OpenFold3-p2 · better than AlphaFold3 and OpenFold3-p2 on DNA |
| OpenBind success-valid（论文图 5 标注 top-25；步长尺度 $`\eta=1.0`$ · top-25 as labelled in the paper's Fig. 5; step scale $`\eta=1.0`$） | 42.1% | 领先 OpenFold3-p2 35.5%、AlphaFold3 25.8%；仅落后于 Protenix-v1 与按模态微调的 OpenFold3-p2 · ahead of OpenFold3-p2 35.5% and AlphaFold3 25.8%; behind only Protenix-v1 and a modality-specific fine-tuned OpenFold3-p2 |

**怎么比。** 「对比」一栏先列论文点名的基线；FoldBench 前三行里更强的基线，是从图 3b 的柱子上读出的近似值（论文正文没有给数字）。各行也不是同口径：论文附录 H 说明，已发表的基线数值是各自目标集上的 top-1，「只能与 ranked 结果相比」；OpenBind 一行标为 top-25，论文没有定义这个词，如果它指 25 个样本里取最好，那就是 oracle 数字，不能和 ranked 行放在一起比。表里没有列出抗体–抗原和蛋白–RNA 两类：论文说这两类上 SimpleFold2 落后于现有模型。论文称单体和蛋白–DNA 上它有竞争力、与基线相当，但上表里蛋白–DNA 的 68.9% 低于每一个基线，蛋白–蛋白也低于其余所有基线。

**EN** · **How to read the comparisons.** The comparison column lists the baselines the paper names first; where stronger baselines exist (the first three FoldBench rows) their values are approximations read off the bars of Fig. 3b, because the text gives none. Nor are the rows like for like: Appendix H says published baseline values are top-1 predictions on their own target sets and are comparable only with ranked results, and the OpenBind row is labelled top-25, a term the paper does not define; if it means the best of 25 samples it is an oracle number and cannot sit beside the ranked rows. Antibody–antigen and protein–RNA are not in the table: SimpleFold2 trails existing models on both. On monomers and protein–DNA the paper calls it competitive or comparable, but its 68.9% on protein–DNA is below every baseline in the table above, and its protein–protein value is below every other baseline too.

![OpenBind results and inference-time scaling](docs/figures/fig5_openbind_scaling.png)

*图源 / Source: Wang, Dilip, Susskind & Bautista, [arXiv:2612.08478](https://arxiv.org/abs/2612.08478), Figure 5, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), cropped.*

**图 5 怎么读。** (a) OpenBind：深色实心要求 RMSD ≤ 2 Å、PB-valid 且 lDDT-PLI ≥ 0.8，浅色斜纹延伸只要求 RMSD ≤ 2 Å 且 PB-valid；论文把这张图标为 top-25 成功率，SimpleFold2 在此用步长尺度 1.0（其余基准用 1.5）。(b)(c) 推理时间缩放（(b) 是 Runs N' Poses 中口袋相似度低于 40 的最难子集，(c) 是 FoldBench 蛋白–DNA，SimpleFold2 用 100 步采样，所以纵轴与本节表里全量 Runs N' Poses 的 68.3% 不可直接比）：横轴是每个靶标的墙钟时间（对数坐标），空心是 oracle，实心是模型按自己的置信度选出的 ranked。在同样的墙钟预算下 SimpleFold2 的 oracle 高于 ESMFold2 和 OpenFold3-p2，但它自己的 ranked 曲线几乎不随采样数上升；换成 ESMFold2 的置信头排序（浅蓝）后曲线才抬高（(b) 里随采样数从约 33% 升到 36.4%，(c) 里整体高出约 3 点，自身也几乎是平的）。这正是第 6 节引的那组数字（33.2% → 36.4%、72.3% → 76.0%）说明的：瓶颈在排序，不在采样。

**EN** · **Reading Fig. 5.** (a) OpenBind: the dark solid part requires RMSD ≤ 2 Å, PB-valid and lDDT-PLI ≥ 0.8, the light hatched extension only RMSD ≤ 2 Å and PB-valid; the paper labels the panel top-25 success, and SimpleFold2 is sampled there with step scale 1.0 (1.5 elsewhere). (b)(c) Inference-time scaling ((b) is the hardest Runs N' Poses subset, pocket similarity below 40, and (c) FoldBench protein–DNA, with SimpleFold2 at 100 sampling steps, so the y-axes are not comparable with the 68.3% of the full Runs N' Poses set in the table above): the x-axis is wall-clock per target (log scale), hollow markers are the oracle and filled ones the sample the model picks with its own confidence (ranked). At an equal wall-clock budget SimpleFold2's oracle is above ESMFold2's and OpenFold3-p2's, but its own ranked curve barely rises with more samples; it is lifted only when ESMFold2's confidence head does the ranking (light blue; in (b) it climbs from about 33% to 36.4% as samples are added, in (c) it sits about 3 points higher and is itself nearly flat). That is what the numbers quoted in §6 (33.2% to 36.4%, 72.3% to 76.0%) show: the bottleneck is ranking, not sampling.

**推理成本分解**（论文附录 I，单张 H100，每个 seed = 一次主干 + 5 个扩散样本）：

| 模型 · model | pLM | 主干 · trunk | 扩散 · diffusion | 置信 · confidence | 其它 · other | 合计 |
|---|---|---|---|---|---|---|
| SimpleFold2（1 次主干） | 0.24 | 0.01 | 3.06 | 0.63 | 0.39 | **4.34 s** |
| OpenFold3-p2（11 次主干，默认） | – | 24.30 | 16.76 | 0.71 | 1.00 | 42.77 s |
| ESMFold2（11 次主干，默认） | 0.08 | 7.16 | 6.64 | 0.15 | 1.64 | 15.67 s |

注意这些计时**不含** MSA 搜索，也**不含每个靶标的数据准备**；而且各模型用的是各自的默认配置：SimpleFold2 是 bf16 加 `torch.compile` 与 100 步采样（本仓库默认 200 步），OpenFold3-p2 是 fp32 与 200 步，ESMFold2 是 bf16 与 68 个有效步。

**只用 PDB 训练**（§4.6）：25 样本平均，Runs N' Poses 63.6% vs 完整模型 64.6%——蒸馏数据不是性能的来源，它主要帮助放大，增益最大的是单体（蛋白 lDDT：有蒸馏数据 0.834，仅 PDB 0.770）。

**EN** · SimpleFold2 has the highest oracle of any model on Runs N' Poses and is near the top on protein–ligand there; on FoldBench protein–ligand it sits mid-table in Fig. 3b (ahead of Boltz-1 and Chai-1, behind AlphaFold3, OpenFold3-p2 and Protenix-v1); it reaches 42.1% success-valid on OpenBind (the paper labels Fig. 5a "top-25 success") against 35.5% for OpenFold3-p2 and 25.8% for AlphaFold3, behind only Protenix-v1 and a modality-specific fine-tuned OpenFold3-p2 (SimpleFold2 was sampled there with step scale $`\eta=1.0`$ rather than the default 1.5). The paper calls it competitive on monomers and comparable on protein–DNA, although in the table above its protein–DNA and protein–protein values are below every baseline, and says it is behind on antibody–antigen and protein–RNA. Its per-seed cost (one trunk pass plus 5 diffusion samples on one H100, paper Appendix I) is 4.34 H100-seconds against 42.77 for OpenFold3-p2 and 15.67 for ESMFold2, which run 11 trunk passes by default — timings that exclude MSA search and per-target data preparation, and that run each model in its own default configuration: SimpleFold2 in bf16 with `torch.compile` and 100 sampling steps (the default here is 200), OpenFold3-p2 in fp32 with 200 steps, ESMFold2 in bf16 with 68 effective steps. Trained on PDB data alone (§4.6 of the paper) it still reaches 63.6% on Runs N' Poses (average over 25 samples) against 64.6% for the full model, so distilled data is not where the performance comes from; it mainly helps the model scale, with the largest gain on monomers (protein lDDT 0.834 with it against 0.770 without).

---

## 8. 论文 ↔ 代码对照 · Paper ↔ code map

| 论文 · paper | 代码 · code |
|---|---|
| §3.1 架构（图 2） | `model/flow_transformer.py::BioMoleculeFlowTransformer.forward` |
| §3.1 编码器与 $`t`$ 无关 | `_encoder_forward` + `blocks.py::TransformerBlock`（无 adaLN） |
| §3.1 多 pLM 融合（表 2a） | `_combine_esm_layers`；维度见 `model/plm/dims.py` |
| §3.1 通道拼接条件（表 2b） | `_residue_flow_forward` + `flow_latent_project` |
| §3.1 adaLN 解码器 | `blocks.py::DiTBlock` + `layers.py::AdaLNProjector` |
| §3.1 轴向 RoPE | `pos_embed.py::NDimRoPE`，轴见各 config 的 `pos_embedder` |
| §3.1 配体键图拉普拉斯 | `data/transforms.py::GraphLaplacian` |
| §3.1 自条件 | `_apply_self_cond` + `sampler.py::sample` 末尾 |
| 式 3.1 $`\ell_{\mathrm{FM}}`$、式 3.2 $`\ell_{\mathrm{lDDT}}`$ · Eq. 3.1, 3.2 | **无实现**（纯推理发行版）· **not implemented** (inference-only release) |
| §3.1 时间步分布 · timestep distribution | **无实现**（仅训练用）· **not implemented** (training only) |
| 附录 B Karras 梯子 | `sampler.py::karras_sigmas` |
| 式 B.2 一步更新 | `sampler.py::SimpleFoldSampler.sample` |
| 式 B.3 低温 ODE、图 7 成对偏置 · Eq. B.3 low-temperature ODE, Fig. 7 pair bias | **无实现**（论文的消融项）· **not implemented** (ablation items in the paper) |
| §3.1 置信模块 | `confidence/head.py::ConfidenceHead` |
| §4.2 / §4.3 论文报告结果用的排序规则 · ranking rules the paper used for its reported results | **无实现**（代码提供的是 AlphaFold3 的完整 `compute_ranking_score`；论文按基准分别用 $`0.8\,\mathrm{ipTM}+0.2\,\mathrm{pTM}`$、$`-\mathrm{ipDE}`$、pLDDT、链对 ipTM，需自行从输出的分项组合）· **not implemented**: the code provides AlphaFold3's full `compute_ranking_score`; the paper uses, per benchmark, $`0.8\,\mathrm{ipTM}+0.2\,\mathrm{pTM}`$, $`-\mathrm{ipDE}`$, pLDDT or chain-pair ipTM, to be combined by hand from the output terms |
| 表 3 模型阶梯 | `configs/sf2_155m / 410m / 850m / 3b.yaml` |
| 附录 E 原子主干窗口 128 | `configs/*.yaml` 的 `mask_n_queries: 32`、`mask_n_keys: 128` |
| §4.6 只用 PDB 的模型 | `configs/sf2_3b_pdbonly.yaml` |

论文没写、代码里有的六处（长度条件、原子主干的坐标 RoPE、R/S 手性特征、融合时的 RMS 归一化、自条件去心、广义拉普拉斯），以及三处需要校准的措辞，详见 [docs/ARCHITECTURE.md §8](docs/ARCHITECTURE.md#8-精读发现与勘误--careful-read-findings-and-errata)。

**EN** · Six things are in the code but not in the paper (length conditioning, coordinate RoPE in the atom trunks, the R/S chirality feature, the RMS normalisation of each pLM's layer mix, the centring of the self-conditioning estimate, and the generalised Laplacian), along with three pieces of wording worth calibrating. They are written up in [docs/ARCHITECTURE.md §8](docs/ARCHITECTURE.md#8-精读发现与勘误--careful-read-findings-and-errata).

---

<a id="installation"></a>

## 9. 安装 · Installation

从 GitHub 仓库安装 `simplefold2` 包：

**EN** · To install the `simplefold2` package from the GitHub repository, run

```bash
git clone https://github.com/apple-aiml-research/ml-simplefold.git
cd ml-simplefold
conda create -n simplefold2 python=3.12
conda activate simplefold2
python -m pip install -U pip; pip install -e .
```

可选：安装 [flash-attn](https://github.com/Dao-AILab/flash-attention)，ESMC-6B 在可用时会用它。

**EN** · Optionally, install [flash-attn](https://github.com/Dao-AILab/flash-attention), which ESMC-6B uses when it is available:

```bash
pip install flash-attn==2.8.3 --no-build-isolation
```

在 Apple silicon 的 Mac 上，带 [MLX](https://github.com/ml-explore/mlx) 安装：

**EN** · On a Mac with Apple silicon, install the package with [MLX](https://github.com/ml-explore/mlx):

```bash
pip install -e ".[mlx]"
```

> **注意：Python 必须是 3.12。** `pyproject.toml` 写的是 `>=3.12,<3.13`，而且 `atomworks==1.0.3` 的依赖 `hydride` 在 3.13 上没有 wheel，只能从源码编译。
>
> **EN** · **Note: Python must be 3.12.** `pyproject.toml` requires `>=3.12,<3.13`, and `hydride`, a dependency of the pinned `atomworks==1.0.3`, has no wheel for 3.13 and would have to be built from source.

---

<a id="example"></a>

## 10. 示例 · Example

[`examples/`](examples) 里的示例查询取自知名 PDB 条目，用来展示所支持的输入：单体、同源二聚体、抗体–抗原复合物、蛋白–DNA 复合物、带 ATP 和 Mg²⁺ 的激酶、带 SMILES 配体的蛋白、糖蛋白，以及两个 FASTA 文件。下面的命令预测其中的激酶（CDK2 + ATP + Mg²⁺）的一个结构；用 `--input examples` 可以把它们全部跑一遍。

**EN** · The repository provides example queries in [`examples/`](examples), built from well-known PDB entries to show the supported inputs: a monomer, a homodimer, an antibody–antigen complex, a protein–DNA complex, a kinase with ATP and Mg²⁺, a protein with a SMILES ligand, a glycoprotein, and two FASTA files. The commands below predict one structure of the kinase, CDK2 with ATP and Mg²⁺; `--input examples` predicts all of them.

### GPU 上用 PyTorch · GPU with PyTorch

在 GPU 上用 PyTorch 预测它：

**EN** · To predict it on a GPU with PyTorch:

```bash
simplefold2 predict --input examples/kinase_atp_mg.json --model simplefold2_3b --out predictions --num-samples 1
```

### Apple silicon 上用 MLX · Apple silicon with MLX

SimpleFold2 可以用 MLX 原生跑在 Apple silicon 的 Mac 上。装好 MLX 后（见[安装](#9-安装--installation)），加上 `--backend mlx`：

**EN** · SimpleFold2 runs natively on Macs with Apple silicon with MLX. With MLX installed (see [Installation](#9-安装--installation)), add `--backend mlx`:

```bash
simplefold2 predict --input examples/kinase_atp_mg.json --model simplefold2_3b --out predictions --num-samples 1 --backend mlx
```

在一台 M2 Max（12 核 CPU、30 核 GPU）、64 GB 内存、macOS 27.0.1、MLX 0.32.4 的 MacBook Pro 上，权重下载完成后这条命令约需 **85 s**。这是 SimpleFold2-3B 的默认设置（fp32、200 步采样）跑 330 个 token；该示例没有 MSA，所以走的是单序列模式。首次运行会因为从磁盘读权重而更慢：这台机器上是 110 s。

**EN** · On a MacBook Pro with an M2 Max (12-core CPU, 30-core GPU) and 64 GB of memory, running macOS 27.0.1 and MLX 0.32.4, this command takes about 85 s once the weights are downloaded. That is SimpleFold2-3B with its default settings (fp32, 200 sampling steps) on 330 tokens; the example has no MSA, so it runs in single-sequence mode. The first run can take longer while the weights are read from disk: 110 s here.

---

<a id="model-card"></a>

## 11. 模型卡 · Model card

| 模型 · model | `--model` | 参数量 · parameters | 训练数据 · training data |
|---|---|---|---|
| [SimpleFold2-3B](https://huggingface.co/apple/simplefold2_3b) | `simplefold2_3b` | 3.3B | PDB + OpenFold3 单体蒸馏数据 · PDB + OpenFold3 monomer distillation |
| [SimpleFold2-3B-PDB-only](https://huggingface.co/apple/simplefold2_3b_pdbonly) | `simplefold2_3b_pdbonly` | 3.3B | 仅 PDB · PDB |
| [SimpleFold2-850M](https://huggingface.co/apple/simplefold2_850m) | `simplefold2_850m` | 856M | 同 3B · as 3B |
| [SimpleFold2-410M](https://huggingface.co/apple/simplefold2_410m) | `simplefold2_410m` | 411M | 同 3B · as 3B |
| [SimpleFold2-155M](https://huggingface.co/apple/simplefold2_155m) | `simplefold2_155m` | 155M | 同 3B · as 3B |
| [SimpleFold2-Confidence](https://huggingface.co/apple/simplefold2_confidence) | `simplefold2_confidence`（用于 `--confidence-model`） | 3.5B | 3B 的主干 + 在其预测上训练的头 · trunk of 3B + head trained on its predictions |

已发布的模型在首次使用时下载到 `~/.cache/simplefold2/<name>`（或 `$SIMPLEFOLD2_CACHE`）。同一份权重也在 Hugging Face 上（见表中链接）；要从那里下载，把 repo id 作为参数即可，例如 `--model apple/simplefold2_3b` 或 `--confidence-model apple/simplefold2_confidence`。

**EN** · A released model is downloaded on first use into `~/.cache/simplefold2/<name>` (or `$SIMPLEFOLD2_CACHE`). The same weights are on Hugging Face (linked in the table); to download them from there, give the repo id instead, e.g. `--model apple/simplefold2_3b` or `--confidence-model apple/simplefold2_confidence`.

---

<a id="inference"></a>

## 12. 推理 · Inference

装好 `simplefold2` 之后，用下面的命令从查询文件预测结构。

**EN** · Once you have the `simplefold2` package installed, you can predict structures from query file(s) via the following command line.

```bash
simplefold2 predict \
    --input [INPUT] \
    --model simplefold2_3b \
    --out [OUTPUT_DIR] \
    --num-samples 5 \
    --msa-mode auto
```

- `--input`：一个查询 `.json`、一个 FASTA 文件，或装着它们的目录。<br/>a query `.json`, a FASTA file, or a directory of them.
- `--model`：已发布的模型（如 `simplefold2_3b`）、它的 Hugging Face repo（如 `apple/simplefold2_3b`），或一个模型目录（见[模型卡](#11-模型卡--model-card)）。<br/>a released model, e.g. `simplefold2_3b`, its Hugging Face repo, e.g. `apple/simplefold2_3b`, or a model directory (see [Model card](#11-模型卡--model-card)).
- `--out`：输出目录。<br/>the output directory.
- `--num-samples`：每个查询生成几个结构，seed 依次为 42、43……（默认 5）；`--seeds 1,2,3` 则直接指定 seed。<br/>structures per query, with seeds 42, 43, ... (default 5); `--seeds 1,2,3` gives the seeds instead.
- `--msa-mode`：`auto`、`provided`、`single` 或 `server`（见[获取 MSA](#14-获取-msa--getting-msas)）。<br/>`auto`, `provided`, `single` or `server` (see [Getting MSAs](#14-获取-msa--getting-msas)).
- `--offload-plm`：让语言模型、结构模型和置信模型在 CPU 与 GPU 之间轮换，任一时刻只有在用的那个在 GPU 上，从而降低显存峰值（SimpleFold2-3B 约省 12 GiB），代价是会损失一些速度；显存够时置信模型会留在 GPU 上。<br/>moves the language models, the structure model and the confidence model between the CPU and the GPU so that only the one in use is there, which lowers the peak GPU memory (for SimpleFold2-3B by about 12 GiB) at some cost in speed; a confidence model stays on the GPU when there is room for it.
- `--confidence`：用置信模型给每个结构打分（见[置信度分数](#16-置信度分数--confidence-scores)）。<br/>scores every structure with the confidence model (see [Confidence scores](#16-置信度分数--confidence-scores)).
- `--backend mlx`：在 Apple silicon 的 Mac 上运行（见 [Apple silicon](#apple-silicon-上用-mlx--apple-silicon-with-mlx)）。<br/>runs on a Mac with Apple silicon (see [Apple silicon](#apple-silicon-上用-mlx--apple-silicon-with-mlx)).

其它选项：`--device`、`--esmc`／`--e1`（本地语言模型权重）、`--force`（即使某个 MSA 与它的链不匹配也继续）、`--overwrite`、`--quiet`。完整列表见 `simplefold2 predict --help`。

**EN** · Other options: `--device`, `--esmc`/`--e1` (local language-model weights), `--force` (run even if an MSA does not match its chain), `--overwrite`, `--quiet`. Run `simplefold2 predict --help` for the full list.

用 `--backend mlx` 时（见 [Apple silicon](#apple-silicon-上用-mlx--apple-silicon-with-mlx)）：

**EN** · With `--backend mlx` (see [Apple silicon](#apple-silicon-上用-mlx--apple-silicon-with-mlx)):

- 同一个 seed 下，MLX 后端给出的结构与 CPU 上的 PyTorch 相同，置信度分数也相同（pLDDT 相差在 0.001 以内）。<br/>For a given seed, the MLX backend gives the same structures as PyTorch on the CPU, and the same confidence scores (pLDDT within 0.001).
- `--offload-plm` 会逐个加载语言模型、结构模型和置信模型，每个阶段从磁盘读取对应的那个。<br/>loads the language models, the structure model and the confidence model one at a time, reading each from disk for its phase.
- `--bf16-weights` 把结构模型的权重矩阵存成 bf16，使其占用的内存减半（计算仍在 fp32）。<br/>stores the structure model's weight matrices in bf16, which halves its memory (the computation stays in fp32).
- `--device`、`--atom-attention` 和 `--matmul-precision` 只对 PyTorch 有效。<br/>only apply to PyTorch.

**采样器：** 每个结构走 200 步 SimpleFold2 的采样器，它沿用 AlphaFold3 的扩散采样器（噪声阶梯 $`\rho=7`$，步长尺度 1.5）。详见[第 5 节](#5-采样器--the-sampler)。

**EN** · **Sampler:** every structure takes 200 steps of SimpleFold2's sampler, which follows AlphaFold3's diffusion sampler (noise schedule with rho 7, step scale 1.5). See [§5](#5-采样器--the-sampler).

**环境变量：** `SIMPLEFOLD2_CACHE` 设置权重缓存目录。`SIMPLEFOLD2_E1_HUB_KERNEL=1` 允许 E1 从 Hugging Face Hub 下载并使用它的 Triton RMSNorm 内核；默认情况下 E1 用自己的 PyTorch RMSNorm，在上游的测试里这也让重复运行逐位可复现。

**EN** · **Environment variables:** `SIMPLEFOLD2_CACHE` sets the weight cache directory. `SIMPLEFOLD2_E1_HUB_KERNEL=1` lets E1 download and use its Triton RMSNorm kernel from the Hugging Face Hub; by default E1 uses its PyTorch RMSNorm, which in the upstream authors' tests also made repeated runs bitwise reproducible.

---

<a id="input-format"></a>

## 13. 输入格式 · Input format

查询用 [OpenFold3](https://github.com/aqlaboratory/openfold-3) 的 JSON 格式：

**EN** · Queries use the [OpenFold3](https://github.com/aqlaboratory/openfold-3) JSON format:

```json
{
  "seeds": [42, 43],
  "queries": {
    "my_complex": {
      "chains": [
        {"molecule_type": "protein", "chain_ids": ["A", "B"], "sequence": "MKTAYIAKQR...",
         "non_canonical_residues": {"5": "SEP"}, "main_msa_file_paths": "msas/a.a3m"},
        {"molecule_type": "dna", "chain_ids": "C", "sequence": "GACCTCTGG"},
        {"molecule_type": "ligand", "chain_ids": "D", "ccd_codes": "ATP"},
        {"molecule_type": "ligand", "chain_ids": "E", "smiles": "CC(=O)Oc1ccccc1C(=O)O"},
        {"molecule_type": "ligand", "chain_ids": "G", "ccd_codes": ["NAG", "NAG"]}
      ],
      "bonded_atom_pairs": [[["A", 11, "ND2"], ["G", 1, "C1"]], [["G", 1, "O4"], ["G", 2, "C1"]]]
    }
  }
}
```

- `chain_ids` 列出一条链的所有拷贝（每个 1–4 个字母或数字）。同一个分子的所有拷贝要写在**同一个** chain 条目里，不要拆成多个条目：多原子配体的键特征假定它的各个拷贝在 token 顺序里相邻。<br/>`chain_ids` lists the copies of a chain (1–4 letters or digits each). Give all copies of a molecule in one entry rather than as separate entries: the bond features of a multi-atom ligand assume that its copies are next to each other.
- `non_canonical_residues` 把 1 起始的位置映射到修饰残基的 CCD 码。<br/>maps 1-based positions to CCD codes of modified residues.
- 配体可以是 CCD 码（多个码组成一个多残基配体，例如聚糖）或 SMILES。已经在 CCD 里的 SMILES 配体会被替换成对应的 CCD 条目；否则由一个 RDKit 构象携带它的立体化学。<br/>Ligands are CCD codes (several codes form one multi-residue ligand, e.g. a glycan) or SMILES. A SMILES ligand that is in the CCD is replaced by its CCD entry; otherwise an RDKit conformer carries its stereochemistry.
- `bonded_atom_pairs` 按 `[chain_id, 残基序号（1 起始）, 原子名]` 添加共价键，例如糖基化或共价配体。<br/>adds covalent bonds as `[chain_id, residue (1-based), atom_name]`, e.g. glycosylation or covalent ligands.
- `main_msa_file_paths` 指向蛋白链的 A3M 或 Stockholm 文件（可以是 gzip）。DNA 与 RNA 链不使用 MSA。<br/>points to A3M or Stockholm files (optionally gzipped) for protein chains. MSAs are not used for DNA and RNA chains.
- `seeds`（顶层或每个查询各自）决定每个 seed 生成一个结构。<br/>sets one structure per seed.
- 配对 MSA 和模板会被接受但忽略，并给出警告。<br/>Paired MSAs and templates are accepted but ignored, with a warning.

一个 FASTA 文件就是一个查询。表头 `>CHAIN_IDS|TYPE[|MSA]` 给出逗号分隔的链 id、类型（`protein`、`dna`、`rna`、`ccd` 或 `smiles`），以及可选的 MSA 路径（写 `none` 表示该链不用 MSA）；没有写类型的记录按蛋白处理，蛋白序列里的 `:` 分隔不同的链。

**EN** · A FASTA file is one query. A header `>CHAIN_IDS|TYPE[|MSA]` gives comma-separated chain ids, the type (`protein`, `dna`, `rna`, `ccd` or `smiles`) and optionally an MSA path, or `none` to run the chain without an MSA; records without a type are proteins, and `:` inside a protein sequence separates chains.

> 💡 为什么"同一分子的拷贝要写在一起"很重要：键图拉普拉斯是按 entity 解的，而一个 entity 的图覆盖"从它第一个成键 token 到最后一个成键 token"的整段。中间夹进别的 entity 会变成孤立节点，**改变特征向量**（`data/transforms.py::GraphLaplacian` 的 docstring 里也写明了这一点）。
>
> 💡 **EN** · Why "all copies in one entry" matters: the bond-graph Laplacian is solved per entity, and an entity's graph spans the tokens from its first to its last bonded token. Tokens of other entities in between become isolated nodes of that graph, which **changes the eigenvectors** (as the docstring of `GraphLaplacian` states).

---

<a id="getting-msas"></a>

## 14. 获取 MSA · Getting MSAs

SimpleFold2 用的是蛋白链的**非配对** MSA。默认 `--msa-mode auto`：有 MSA 的链就用，其余链走单序列模式（对蛋白来说通常精度更低）；`provided` 要求每条蛋白链都有 MSA，`single` 则忽略所有 MSA。获取 MSA 的办法：

**EN** · SimpleFold2 uses unpaired MSAs of the protein chains. With `--msa-mode auto` (default), chains with an MSA use it and the others run in single-sequence mode, which is usually less accurate for proteins; `provided` requires an MSA for every protein chain and `single` ignores the MSAs. To get MSAs:

- 查询量小时，用 `--msa-mode server`（或 `--use-msa-server`）向公开的 [ColabFold](https://github.com/sokrypton/ColabFold) MMseqs2 服务器为没有 MSA 的链检索。每次检索都要在服务器队列里排队，通常几分钟。MSA 会保存在 `OUTPUT_DIR/msas/`，重复序列之间以及后续写入同一输出目录的运行都会复用。**这会把序列发送给第三方服务**，请遵守其使用条款并引用 ColabFold（见 [ACKNOWLEDGEMENTS](ACKNOWLEDGEMENTS)）。<br/>For a few queries, `--msa-mode server` (or `--use-msa-server`) searches the public [ColabFold](https://github.com/sokrypton/ColabFold) MMseqs2 server for the chains without an MSA. Each search waits in the server's queue, usually for a few minutes. The MSAs are saved in `OUTPUT_DIR/msas/` and reused for repeated sequences and by later runs into the same output directory. This sends the sequences to a third-party service; please follow its terms of use and cite ColabFold (see [ACKNOWLEDGEMENTS](ACKNOWLEDGEMENTS)).
- 查询量大、或序列不能离开本机时，用 ColabFold 的 `colabfold_search` 配本地数据库，每条链一个 FASTA 记录，然后把 `main_msa_file_paths` 指向它生成的 A3M 文件。<br/>For many queries, or sequences that should not leave your machine, run ColabFold's `colabfold_search` with a local copy of its databases, one FASTA record per chain, and point `main_msa_file_paths` to the A3M files it writes.
- 其它流程产出的 MSA 同样可用，只要是 A3M 或 Stockholm、且第一行是该链的序列：例如 HHblits、jackhmmer 或 AlphaFold3 的产物（把其数据 JSON 里的 `unpairedMsa` 存成 `.a3m`）。带 A3M 或 Stockholm MSA 的 OpenFold3 查询文件可以直接使用。同一条链的多个文件，或一个目录，会被合并。<br/>MSAs from other pipelines work as well, as A3M or Stockholm files whose first row is the chain's sequence, for example from HHblits, jackhmmer or AlphaFold3 (save the `unpairedMsa` of its data JSON as an `.a3m` file). OpenFold3 query files with A3M or Stockholm MSAs can be used as they are. Several files for one chain, or a directory of them, are merged.

**每个 seed 抽多少行？** 模型是在 $`n_{\text{msa}}=8`$ 的深度上训练与评测的（`configs/*.yaml` 的 `data.n_msa`）。每个 seed 独立地跳过查询行、均匀随机抽最多 8 行，丢掉去 gap 后长度超过 8192 的行，再按上下文预算截断，最后去掉 gap 拼成逗号分隔的串交给 E1（`data/msa.py`）。所以**不同 seed 之间 MSA 抽样和流噪声都不同**。

**EN** · The model is trained and evaluated at depth $`n_{\text{msa}}=8`$. Each seed independently skips the query row, draws up to 8 rows uniformly at random, drops rows whose ungapped length exceeds 8192, caps them by the context budget, and joins them gap-free into a comma-separated context for E1. Seeds therefore differ in both the MSA draw and the flow noise.

---

<a id="outputs"></a>

## 15. 输出 · Outputs

```text
OUTPUT_DIR/
  run_metadata.json                                 # 版本、权重、采样器、设备、计时 · version, weights, sampler, device, timings
  msas/colabfold_<hash>.a3m                         # 来自 ColabFold 服务器的 MSA（--msa-mode server） · MSAs from the ColabFold server (--msa-mode server)
  <query>/inference_query.json                      # 解析后的查询、MSA 来源、seed、警告 · parsed query, MSA sources, seeds, warnings
  <query>/seed_<s>/<query>_seed_<s>_sample_0.cif    # 每个 seed 一个结构 · one structure per seed
```

mmCIF 文件保留你给的链 id、包含全部化学键，可以被 OpenStructure、DockQ 这类严格的工具读取。不使用 `--confidence` 时 B-factor 列为 0。

**EN** · The mmCIF files keep your chain ids, include all bonds and can be read by strict tools such as OpenStructure and DockQ. B-factors are 0 unless you use `--confidence`.

---

<a id="confidence-scores"></a>

## 16. 置信度分数 · Confidence scores

`--confidence` 用 SimpleFold2-Confidence 给每个结构打分。它是一个**独立的模型**：SimpleFold2-3B 的主干（用的是训练权重而非其滑动平均（EMA）），加上一个 AlphaFold3 式的置信头（pAE、pDE、distogram 和逐原子 pLDDT），在该主干自己的预测上训练。对每个结构，它在预测坐标上跑一次主干、再跑一次头。这个头是在 SimpleFold2-3B 的结构上训练与评测的；它也能给其它模型的结构打分，但那些分数没有被评测过。与结构模型不同，这个头有一条带三角乘性更新的成对轨道；它只读最终坐标，所以**加不加 `--confidence`，结构本身完全一样**。注意它的规模上限比结构生成低：论文附录 I 说，这条 $`L\times L\times 64`$ 的成对轨道让置信模块在一张 H100 上按论文的部署方式只放得下约 3.2k token（把语言模型挪到主机内存后约 4.5k），在 B200 上约 7–8k；按这个上限，第 1 节那个 4,960 token（H100，46 GB）的结果只涉及结构生成，不含置信打分。

**EN** · `--confidence` scores every structure with SimpleFold2-Confidence, a separate model: the trunk of SimpleFold2-3B, with its training weights rather than their moving average (EMA), and an AlphaFold3-style confidence head (pAE, pDE, a distogram and per-atom pLDDT) trained on that trunk's own predictions. For each structure it runs the trunk once on the predicted coordinates and the head on the result. The head was trained and evaluated on structures of SimpleFold2-3B; it also scores those of the other models, but its scores on them have not been evaluated. Unlike the structure models, the head has a pair representation with triangle multiplicative updates; it only reads the finished structures, which are the same with and without `--confidence`. Note that its size limit is lower than the generator's: Appendix I of the paper says the $`L\times L\times 64`$ pair track limits the confidence module to about 3.2k tokens on one H100 as deployed (about 4.5k with the pLMs moved to the host) and 7–8k on a B200, so the 4,960-token result of §1 (H100, 46 GB) concerns structure generation only, without confidence scoring.

```bash
simplefold2 predict --input examples/kinase_atp_mg.json --model simplefold2_3b --out predictions --num-samples 1 --confidence
```

它会多出这些输出：

**EN** · It adds these outputs:

```text
  <query>/seed_<s>/<query>_seed_<s>_confidences.json   # 该结构的各项分数 · the scores of this structure
  <query>/seed_<s>/<query>_seed_<s>_pae.npz            # 期望 pAE 与 pDE 矩阵（--write-pae） · expected pAE and pDE matrices (with --write-pae)
  <query>/ranking_scores.csv                           # 按 ranking_score 降序排列的样本 · samples sorted by ranking_score, descending
```

以及 B-factor 列里的逐原子 pLDDT（0–100）。JSON 里有：

**EN** · and the per-atom pLDDT (0–100) in the B-factor column. The JSON holds:

- `ranking_score`：AlphaFold3 的排序分（公式见[第 6 节](#6-置信度与排序分--confidence-and-ranking)；只有一条链有 frame 时，前两项换成 pTM，后两项照加）。<br/>AlphaFold3's ranking score (formula in [§6](#6-置信度与排序分--confidence-and-ranking)): 0.8 ipTM + 0.2 pTM + 0.5 `fraction_disordered` − 100 `has_clash`; when only one chain has a frame, pTM replaces the ipTM/pTM mix and the disorder and clash terms still apply.
- `ptm`、`iptm`、`chain_ptm`、`chain_pair_iptm`：复合物、界面、每条链、每对链的预测 TM 分。<br/>predicted TM-scores of the complex, its interfaces, each chain and each pair of chains.
- `avg_plddt`、`gpde`（按接触加权的预测距离误差，Å）、`fraction_disordered`、`has_clash`（聚合物链之间的空间冲突）。<br/>`avg_plddt`, `gpde` (contact-weighted predicted distance error, Å), `fraction_disordered` and `has_clash` (steric clash between polymer chains).
- `complex_iplddt` 与 `complex_ipde`：偏向配体与界面加权的 pLDDT，以及链间接触的预测距离误差（越低越好；没有界面时为 null），定义同 Boltz-2。<br/>pLDDT weighted towards ligands and interfaces, and the predicted distance error of inter-chain contacts (lower is better; null without an interface), as in Boltz-2.
- `ligand_iptm`：每条配体链与各聚合物链 ipTM 的平均。<br/>for each ligand chain, its mean ipTM with the polymer chains.

配合 `--offload-plm` 时，显存够的话置信模型会与结构模型一起留在 GPU 上，否则二者轮换。用 `--backend mlx` 时置信模型同样在 MLX 里运行（见 [Apple silicon](#apple-silicon-上用-mlx--apple-silicon-with-mlx)）。

**EN** · With `--offload-plm`, the confidence model stays on the GPU next to the structure model when there is room for it, and takes turns with it otherwise. With `--backend mlx` the confidence model runs in MLX as well (see [Apple silicon](#apple-silicon-上用-mlx--apple-silicon-with-mlx)).

---

## 17. 热点实测与为什么没有 Rust · Measured hot paths, and why there is no Rust

本 fork 按惯例先做性能剖析，再决定要不要上 Rust 加速。结论是：**不上**；但剖析找到了一处值得在 Python 里修的热点，已经改了。完整的表格、剖析和复现命令见 [docs/ARCHITECTURE.md 第 7 节](docs/ARCHITECTURE.md#7-性能与热点实测--where-the-time-actually-goes)。

数字来自一台 **Apple M2 MacBook Air（8 核，16 GB，PyTorch 2.8，fp32，仅 CPU）**，测量时机器还在跑别的任务，所以除了数据管线两行（热态取同一进程里的第三遍，冷启动只跑一次）外，都是多次重复里的最好值，绝对值只当上界看，**新旧对比的比值比绝对值可靠**。这不是与论文 H100 数字的比较，只回答一个问题：除了 Transformer，还有没有值得改写的 CPU 热点。

| 被测对象 · measured | 结果 · result |
|---|---|
| 去噪器一步，155M，330 token · one denoiser step | 0.32–0.50 s，一个 200 步样本 63–100 s · 0.32–0.50 s per step, 63–100 s per 200-step sample |
| 整条数据管线，kinase 示例（热态） · the data pipeline, warm | 0.7–1.0 s；冷启动再加 3–4 s（每个进程一次）· 0.7–1.0 s; a cold start adds 3–4 s, once per process |
| 九个示例查询合计 · all nine example queries | 热态 4.5–6.0 s，新进程里 13.8–15.2 s · 4.5–6.0 s warm, 13.8–15.2 s in a fresh process |
| 链对 ipTM 矩阵，2000 token / 28 链 · chain-pair ipTM matrix | 改动前 1.3–2.7 s，现在 0.21–0.58 s · 1.3–2.7 s before, 0.21–0.58 s now |

**为什么不加 Rust。** 在这台 CPU 上数据准备只占一个样本的约 **1%**（默认 5 个样本时约 0.2%）。在 GPU 上，按论文附录 I 的 H100 数字（3B 模型；一个 seed 是一次主干加 5 个扩散样本，100 步采样，4.34 s，含语言模型、不含数据准备），同样的 0.7–1.0 s 占「准备加一个 seed」总时间的 14–19%，跑 5 个 seed（25 个样本）时占 3–4%（推算，不是实测）。本仓库默认的 5 个样本（`--num-samples 5`）是 5 个 seed、每个一个结构，样本数只相当于论文的一个 seed，所以默认运行大致应对照这个 14–19%（默认 200 步采样时扩散部分翻倍，约 9–12%）。而且这 0.7–1.0 s 里一半以上不在本仓库：最大的单项是 atomworks 的 `atom_array_from_rdkit`（这个查询里调用 902 次，占剖析时间的 52%），其次是 atomworks 的手性特征（24%）和结构解析（21%）；本仓库自己的参考构象特征变换（内部也会调用那个 RDKit 转换）占 20%。这些是累计时间，互相重叠，不能相加。把本仓库自己的代码换成无限快的 Rust，最多省掉很小的一块；工具链、双平台 CI 和数值一致性契约的成本换不来可观测的收益。

**唯一的代码改动：链对 ipTM。** `compute_chain_pair_iptm_matrix` 以前对每一对链都复制一份长度为 $`T`$ 的整行再整块加权，现在只读两个链间块。交替计时的加速比：330 token / 2 链 1.9–2.1×，1000 / 8 链 2.5–3.5×，2000 / 28 链 4.6–6.3×，3000 / 28 链 4.8–7.3×。**在 CPU 上新旧结果逐位相同**（`tests/test_chain_pair_iptm.py`），但这是观察到的，不是 PyTorch 保证的：在 MPS 上有些链对差 1 到 3 个 float32 ulp，CUDA 没试。这个矩阵**不参与排序分**，只写进 `chain_pair_iptm` 和 `ligand_iptm` 两项输出，所以这是速度修复，不改变选哪个样本。

**EN** · This fork profiles before reaching for Rust, and the verdict is **no Rust**; the profile did turn up one Python hot path worth fixing, which is fixed. Full tables, the profile and the commands to reproduce are in [docs/ARCHITECTURE.md §7](docs/ARCHITECTURE.md#7-性能与热点实测--where-the-time-actually-goes). The numbers come from an Apple M2 MacBook Air (8 cores, 16 GB, PyTorch 2.8, fp32, CPU only) that was running other jobs at the same time, so, except for the two data-pipeline rows (warm: the third pass in one process; cold: a single run), they are best-of-N values, absolute times are upper bounds, and **the old-against-new ratios are more trustworthy than the absolute times**. This is not a comparison with the paper's H100 figures; it answers one question: besides the transformer, is there a CPU hot path worth rewriting?

**EN · Why no Rust.** On this CPU data preparation is about **1%** of a sample (about 0.2% with the default five). On a GPU, with the paper's Appendix I figure of 4.34 s per seed on an H100 (the 3B model; one seed is one trunk pass plus five diffusion samples at 100 steps, pLMs included, data preparation excluded), the same 0.7–1.0 s is 14–19% of the time for preparation plus one seed and 3–4% with five seeds, i.e. 25 samples (an inference, not a measurement). Mind the unit: this repository's default of five samples (`--num-samples 5`) is five seeds with one structure each, as many structures as one paper seed, so a default run roughly compares with the 14–19% (about 9–12% at the default 200 steps). And more than half of that 0.7–1.0 s is outside this repository: the largest item is atomworks' `atom_array_from_rdkit` (902 calls for this query, 52% of the profiled time), then atomworks' chirality features (24%) and structure parser (21%); this repository's own reference-feature transform (which also calls that RDKit conversion) is at 20%. These are cumulative times: they overlap and do not add up. An infinitely fast Rust port of this repository's own code would save only a small part, and a toolchain, two-platform CI and a numerics contract cost more than that returns.

**EN · The one code change: chain-pair ipTM.** `compute_chain_pair_iptm_matrix` used to copy whole rows of length $`T`$ for every pair of chains and weight the whole block; now it reads only the two inter-chain blocks. Speed-ups from alternating timings: 1.9–2.1× at 330 tokens and 2 chains, 2.5–3.5× at 1,000 and 8, 4.6–6.3× at 2,000 and 28, 4.8–7.3× at 3,000 and 28. **On CPU old and new results are bit-identical** (`tests/test_chain_pair_iptm.py`), but that is observed, not guaranteed by PyTorch: on MPS some pairs differ by one to three float32 ulp, and CUDA was not tried. The matrix **does not enter the ranking score**; it only feeds the `chain_pair_iptm` and `ligand_iptm` outputs, so this is a speed fix that does not change which sample is chosen.

剖析脚本 · the profiling scripts:

```bash
python bench/profile_pipeline.py --input examples/*.json examples/*.fasta --no-profile --repeat 3
python bench/profile_cpu_paths.py --device cpu --what all --repeat 5
python bench/bench_chain_pair_iptm.py --repeat 5
```

---

<a id="citation"></a><a id="acknowledgements"></a><a id="license"></a>

## 18. 引用、致谢与许可 · Citation, acknowledgements and licence

如果这份代码对你有用，请引用以下论文：

**EN** · If you found this code useful, please cite the following papers:

```bibtex
@article{simplefold2,
  title={SimpleFold2: Efficient Biomolecular Co-folding with Transformers},
  author={Wang, Yuyang and Dilip, Rohit and Susskind, Joshua M. and Bautista, Miguel Angel},
  journal={arXiv preprint arXiv:2612.08478},
  year={2026}
}

@inproceedings{simplefold,
  title={SimpleFold: Folding Proteins is Simpler than You Think},
  author={Wang, Yuyang and Lu, Jiarui and Jaitly, Navdeep and Susskind, Joshua and Bautista, Miguel Angel},
  booktitle={International Conference on Learning Representations},
  year={2026}
}
```

想了解上一代模型 SimpleFold，请看 [`simplefold1`](https://github.com/apple-aiml-research/ml-simplefold/tree/simplefold1) 分支。

**EN** · If you are interested in SimpleFold, the upstream authors' previous model, please see the [`simplefold1`](https://github.com/apple-aiml-research/ml-simplefold/tree/simplefold1) branch.

**致谢 · Acknowledgements.** 上游代码建立在多个开源项目之上，详见 [ACKNOWLEDGEMENTS](ACKNOWLEDGEMENTS)。采样器起自 [Protenix](https://github.com/bytedance/Protenix)（Apache 2.0），置信头与指标取自 Protenix、[OpenFold3](https://github.com/aqlaboratory/openfold-3)（Apache 2.0）、[la-proteina](https://github.com/NVIDIA-Digital-Bio/la-proteina)（Apache 2.0）与 [Boltz](https://github.com/jwohlwend/boltz)（MIT），特征化变换起自 [atomworks](https://github.com/RosettaCommons/atomworks)（BSD 3-Clause）。MLX 版的语言模型另源自 Profluent-E1（Clickthrough License）与 ESM（Cambrian Open License），见各文件头部和 ACKNOWLEDGEMENTS。

**EN** · The upstream codebase is built using multiple open-source contributions, please see [ACKNOWLEDGEMENTS](ACKNOWLEDGEMENTS) for more details. The sampler started from [Protenix](https://github.com/bytedance/Protenix) (Apache 2.0); the confidence head and metrics are adapted from Protenix, [OpenFold3](https://github.com/aqlaboratory/openfold-3) (Apache 2.0), [la-proteina](https://github.com/NVIDIA-Digital-Bio/la-proteina) (Apache 2.0) and [Boltz](https://github.com/jwohlwend/boltz) (MIT); the featurisation transforms started from [atomworks](https://github.com/RosettaCommons/atomworks) (BSD 3-Clause). The MLX language-model ports also derive from Profluent-E1 (Clickthrough License) and ESM (Cambrian Open License); see the file headers and ACKNOWLEDGEMENTS.

**许可 · Licence.** 使用本仓库的代码前请阅读 [LICENSE](LICENSE)（MIT），使用发布的模型前请阅读 [LICENSE_MODEL](LICENSE_MODEL)。本 README 与 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) 中引用的论文插图来自 arXiv:2612.08478，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用，均已注明出处与改动（裁切）；`assets/fig1_overview.png` 同样是论文的图 1（上游仓库原样附带，这里没有改动），也按 CC BY 4.0，`assets/` 下其余文件（页眉图）随仓库的 MIT 许可。

**EN** · Please check out the repository [LICENSE](LICENSE) before using the provided code and [LICENSE_MODEL](LICENSE_MODEL) for the released models. The paper figures reused in this README and in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) come from arXiv:2612.08478 under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), each with a credit and a note of the change (cropped). `assets/fig1_overview.png` is likewise the paper's Figure 1, shipped by upstream and not changed here, so it is also CC BY 4.0; the other files under `assets/` (the header graphics) follow the repository's MIT licence.
