# SimpleFold2 架构详解 · Architecture walkthrough

本文把论文 [SimpleFold2: Efficient Biomolecular Co-folding with Transformers](https://arxiv.org/abs/2612.08478)（arXiv:2612.08478v2，2026-12-08）和本仓库的代码逐行对上：每个公式指向它所在的文件和函数，每个配置项指向它在论文表格里的位置，并记录两者不一致的地方。

**EN** · This document lines the paper ([SimpleFold2: Efficient Biomolecular Co-folding with Transformers](https://arxiv.org/abs/2612.08478), arXiv:2612.08478v2, 8 December 2026) up against the code in this repository: every formula points at the file and function that implements it, every config entry at its place in the paper's tables, and the places where the two disagree are written down.

每节先中文、后英文（**EN**）。式号（式 3.1、附录里的式 B.2 等）是论文自己的编号；代码位置写成 `文件:行` 或 `文件::函数`。

**EN** · Each section is in Chinese first, then English (**EN**). Equation numbers (Eq. 3.1, or Eq. B.2 in the appendix) are the paper's own; code is cited as `file:line` or `file::function`.

> 论文按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 发布，所以本文引用的论文插图都已注明出处与改动（裁切）。代码与 `assets/` 下的页眉图按仓库的 [MIT 许可](../LICENSE)；`assets/fig1_overview.png` 是论文的图 1（上游原样附带），同样按 CC BY 4.0；模型权重另有 [LICENSE_MODEL](../LICENSE_MODEL)。
>
> **EN** · The paper is published under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), so the figures reused here carry a credit and a note of the change (cropped). The code and the header graphics under `assets/` follow the repository's [MIT licence](../LICENSE); `assets/fig1_overview.png` is the paper's Figure 1 (shipped by upstream) and is also CC BY 4.0; the released weights have their own [LICENSE_MODEL](../LICENSE_MODEL).

## 目录 · Contents

1. [一页纸读懂 · The paper on one page](#1-一页纸读懂--the-paper-on-one-page)
2. [仓库结构 · Repository layout](#2-仓库结构--repository-layout)
3. [一次预测的完整路径 · One prediction, end to end](#3-一次预测的完整路径--one-prediction-end-to-end)
4. [逐组件拆解 · Component by component](#4-逐组件拆解--component-by-component)
5. [论文的损失 vs 代码优化的损失 · The loss in the paper vs the loss the code optimises](#5-论文的损失-vs-代码优化的损失--the-loss-in-the-paper-vs-the-loss-the-code-optimises)
6. [论文 ↔ 代码对照表 · Paper ↔ code map](#6-论文--代码对照表--paper--code-map)
7. [性能与热点实测 · Where the time actually goes](#7-性能与热点实测--where-the-time-actually-goes)
8. [精读发现与勘误 · Careful-read findings and errata](#8-精读发现与勘误--careful-read-findings-and-errata)

---

## 1. 一页纸读懂 · The paper on one page

SimpleFold2 把"共折叠"（co-folding，联合预测蛋白质与蛋白质／核酸／小分子配体复合物的全原子结构）当成一个**条件生成问题**，用的全是通用 Transformer 模块：没有成对表示（pair representation）、没有三角更新（triangle updates）、没有深层 MSA 栈、没有模板、没有循环（recycling）、没有等变模块。序列信息由两个冻结的蛋白语言模型提供（ESMC-6B 与 E1-600M，后者把 MSA 作为上下文读入），结构由一个流匹配（flow matching）解码器生成。

**EN** · SimpleFold2 treats biomolecular co-folding as a conditional generative problem and builds it out of ordinary transformer blocks only: no pair representation, no triangle updates, no deep MSA stack, no templates, no recycling, no equivariant modules. Sequence information comes from two frozen protein language models (ESMC-6B and E1-600M, the latter reading the MSA in context) and the structure is produced by a flow-matching decoder.

![SimpleFold2 architecture](figures/fig2_architecture.png)

*图源 / Source: Wang, Dilip, Susskind & Bautista, [arXiv:2612.08478](https://arxiv.org/abs/2612.08478), Figure 2, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), cropped.*

**图 2 怎么读。** 左半（紫框）是**编码器**：蛋白序列分别送进冻结的 ESMC 和 E1，各自对所有层的隐藏状态做一次"学出来的加权和"（layer-wise sum），拼接后再由一个可训练的编码主干（encoding trunk）和其它链（配体、核酸）一起处理。右半（青框）是**流匹配解码器**：加噪的原子坐标经原子编码器升到残基级 token，与编码器输出**沿通道维拼接**（不是交叉注意力），过深层残基主干，再由原子解码器回到原子空间，输出速度场。时间 $`t`$ 只通过 adaLN 进入解码器——编码器与 $`t`$ 无关，所以整条采样轨迹只跑一次编码器。

**EN · Reading Fig. 2.** Left (purple): the **encoder**. Protein sequences go through frozen ESMC and E1; the hidden states of every layer of each model are mixed by a learned weighted sum, concatenated, and processed together with the other chains (ligands, nucleic acids) by a trainable encoding trunk. Right (teal): the **flow-matching decoder**. Noised atomic coordinates are lifted to residue-level tokens by an atom encoder, concatenated **in-channel** with the encoder output (not cross-attended), passed through a deep residue trunk, and brought back to atom space by an atom decoder, which emits the velocity. The time $`t`$ enters only the decoder, through adaLN — the encoder is independent of $`t`$, so it runs once for a whole sampling trajectory.

### 1.1 流匹配，一句话 · Flow matching in one line

训练时在噪声 $`\varepsilon\sim\mathcal N(0,I)`$ 与真实结构 $`x_1`$ 之间取线性插值，网络回归瞬时速度：

```math
x_t=t\,x_1+(1-t)\,\varepsilon,\qquad v^\star_t=x_1-\varepsilon,\qquad v_\theta(x_t,c,t)\approx\mathbb E\!\left[x_1-\varepsilon\mid x_t,t\right]
```

$`t=1`$ 是干净结构，$`t=0`$ 是纯噪声；$`c`$ 是条件（序列、MSA、配体图等）。采样就是从噪声出发沿速度场积分。代码里没有直说这个约定，但它可以从 [`model/sampler.py:14-21`](../simplefold2/model/sampler.py) 模块 docstring 的插值式 `y = t*x1 + (1-t)*x0` 和 `sigma_r = (1-t)/t` 读出来（`sigma_r` 就是 §4.7 里的噪声水平 $`\sigma`$）。

**EN** · Training interpolates linearly between noise $`\varepsilon`$ and the true structure $`x_1`$ and regresses the instantaneous velocity; $`t=1`$ is clean data and $`t=0`$ is pure noise; $`c`$ is the conditioning (sequence, MSA, ligand graph and so on). Sampling integrates the velocity field from noise. The code never states the convention outright, but it can be read off the module docstring of [`model/sampler.py:14-21`](../simplefold2/model/sampler.py), from the interpolant `y = t*x1 + (1-t)*x0` and `sigma_r = (1-t)/t` (`sigma_r` is the noise level $`\sigma`$ of §4.7).

### 1.2 它为什么快 · Why it is fast

AlphaFold 系的主干要维护一个 $`L\times L\times n_{\text{chan}}`$ 的成对张量（$`L`$ 是 token 数，沿用论文的记号，后文的张量形状里记作 $`T`$；论文也把通道数记作 $`c`$，这里改记 $`n_{\text{chan}}`$ 以免与条件 $`c`$ 撞号），并用三角操作更新它，代价是 $`O(L^3)`$。SimpleFold2 的生成器里**没有任何成对状态**，每一层都是普通注意力或 MLP，代价是 $`O(L^2)`$，而且能直接吃现代 Transformer 的内核与编译优化。论文报告：显存约为 AlphaFold 系的 $`0.3\times`$，1700 残基复合物快约 $`10\times`$，单卡 H100 上 4960 token 的复合物在 600 步采样下每个样本 42 s、峰值 46 GB（含语言模型）。

**EN** · AlphaFold-style trunks carry an $`L\times L\times n_{\text{chan}}`$ pair tensor ($`L`$ is the number of tokens, the paper's letter, written $`T`$ in the tensor shapes below; the paper also calls the channel count $`c`$, renamed here so that it does not clash with the conditioning $`c`$) updated by triangle operations at $`O(L^3)`$. SimpleFold2's generator keeps no pair state at all — every layer is ordinary attention or an MLP, at $`O(L^2)`$ — so it inherits the kernels and compiler support of modern transformers. The paper reports about $`0.3\times`$ the memory of AlphaFold-style models, roughly $`10\times`$ faster at 1700 residues, and a 4,960-token complex at 42 s per sample with 600 sampling steps and a 46 GB peak on one H100 including the pLMs.

![Large assemblies](figures/fig14_assemblies.png)

*图源 / Source: Wang, Dilip, Susskind & Bautista, [arXiv:2612.08478](https://arxiv.org/abs/2612.08478), Figure 14, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), cropped.*

**图 14 怎么读。** 三个大装配体，上排实验结构、下排 SimpleFold2 预测（每个面板取与实验结构 TM 分最高的样本，所以下面的 TM 值是最优样本的，不是 ranked 样本的）：30S 核糖体亚基 1J5E（4,056 token，TM 0.91）、20S 蛋白酶体 1PMA（6,216 token、28 条链但只有两种不同序列，TM 0.82）、4YBB（10,811 token，TM 0.63）。都是单张 B200、600 步采样、单序列输入（无 MSA、无模板）。1PMA 另外用了两个训练无关的引导势把同序列链分开（见 §8 的说明）。

**EN · Reading Fig. 14.** Three large assemblies, experimental on top and SimpleFold2 below (each panel shows the sample with the best TM-score against the experimental structure, so the TM values are best-sample figures, not ranked ones): the 30S ribosomal subunit 1J5E (4,056 tokens, TM 0.91), the 20S proteasome 1PMA (6,216 tokens, 28 chains from two distinct sequences, TM 0.82) and 4YBB (10,811 tokens, TM 0.63). All on a single B200 with 600 sampling steps from single sequences, no MSA and no templates. 1PMA additionally used two training-free guidance potentials to keep copies of the same chain apart (see §8).

### 1.3 它在哪儿强、在哪儿弱 · Where it wins and where it does not

![FoldBench and Runs N' Poses results](figures/fig3_results.png)

*图源 / Source: Wang, Dilip, Susskind & Bautista, [arXiv:2612.08478](https://arxiv.org/abs/2612.08478), Figure 3, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), cropped.*

**图 3 怎么读。** (a) Runs N' Poses 按口袋与训练集的 SuCOS 相似度分箱；实心柱是模型按自己置信度选出的样本，斜纹是 25 个样本里的最优（oracle）。SimpleFold2 整体 ranked 68.3%，oracle 79.1%（全场最高）；即使在相似度最低的四个箱（372 个实例）也有 37.6%，与 AlphaFold3 的 37.1% 和 ESMFold2 的 40.6% 相当。(b) FoldBench 界面成功率：论文的措辞是蛋白–配体、蛋白–DNA、蛋白–多肽上"表现相当"——蛋白–配体 52.2% 高于 Boltz-1 的 50.0% 与 Chai-1 的 44.9%，蛋白–多肽 76.5% 高于 OpenFold3-p2 的 73.8%，蛋白–DNA 68.9% 低于 ESMFold2-MSA 与 OpenFold3-p2 的 73.7%。这些是论文点名的比较对象；图 3b 的柱子显示更强的基线也存在（蛋白–配体上 AlphaFold3、OpenFold3-p2、Protenix-v1 约 56–59%，蛋白–多肽上最强的约 90%，读自图），所以 SimpleFold2 在 FoldBench 的蛋白–配体界面上居中，并非领先。蛋白–蛋白界面上 SimpleFold2 约 60%，低于图 3b 里其余所有基线（约 68–75%，读自图；论文正文没有给这个数字）。抗体–抗原与蛋白–RNA 明显落后。(c) 单体 lDDT：蛋白 0.84、DNA 0.547、RNA 0.543。

论文自己的解释：数据多的类别（单体、蛋白–配体）通用架构够用甚至更好；数据稀少的类别（抗体–抗原）里，AlphaFold 系的成对归纳偏置帮了忙，而 SimpleFold2 得从数据里学这套几何。另一个明确承认的短板是**置信模块**：oracle 与 ranked 的差距很大。在推理时间缩放实验里（Runs N' Poses 中口袋相似度低于 40 的最难子集，256 个独立 seed，100 步而非默认 200 步采样），改用 ESMFold2 的置信头给同样的 SimpleFold2 样本排序，ranked 成功率从 33.2% 升到 36.4%，FoldBench 蛋白–DNA 从 72.3% 升到 76.0%——所以排序才是瓶颈。注意这些是 256 个 seed 下的数字（Runs N' Poses 取最难子集，蛋白–DNA 取 FoldBench 的蛋白–DNA 靶标），与上面全量 Runs N' Poses 的 68.3% 不可直接比较。

**EN · Reading Fig. 3.** (a) Runs N' Poses binned by the SuCOS-pocket similarity of the binding site to the training set; solid bars are the sample each model picks with its own confidence, hatched extensions the best of 25 (oracle). SimpleFold2 reaches 68.3% ranked and 79.1% oracle, the highest oracle of any model, and still 37.6% on the 372 instances in the four lowest-similarity bins, on par with AlphaFold3's 37.1% and ESMFold2's 40.6%. (b) FoldBench interfaces: the paper's own word is *comparable* on protein–ligand, protein–DNA and protein–peptide — 52.2% on protein–ligand against 50.0% for Boltz-1 and 44.9% for Chai-1, 76.5% on protein–peptide against 73.8% for OpenFold3-p2, and 68.9% on protein–DNA against 73.7% for both ESMFold2-MSA and OpenFold3-p2. Those are the comparisons the paper names; the bars of Fig. 3b show stronger baselines too (AlphaFold3, OpenFold3-p2 and Protenix-v1 at about 56–59% on protein–ligand and the best at about 90% on protein–peptide, read off the figure), so on FoldBench protein–ligand SimpleFold2 is mid-table rather than leading. On protein–protein SimpleFold2 is at about 60%, below every other baseline in Fig. 3b (about 68–75%, read off the figure; the text gives no number). Antibody–antigen and protein–RNA are clearly behind. (c) Monomer lDDT: protein 0.84, DNA 0.547, RNA 0.543. The paper's own reading is that the general-purpose architecture is competitive or better where data are plentiful and falls behind where they are scarce (in AlphaFold-style models the pair inductive bias helps most there, whereas SimpleFold2 has to learn that geometry from data, as in antibody–antigen), and that its confidence module — not its samples — is the bottleneck, the oracle-versus-ranked gap being large: in the inference-time-scaling experiment (the hardest Runs N' Poses subset, pocket similarity below 40, at 256 independent seeds and 100 sampling steps rather than the default 200), ranking the same SimpleFold2 structures with ESMFold2's confidence head raises ranked success from 33.2% to 36.4%, and from 72.3% to 76.0% on FoldBench protein–DNA. Those are 256-seed figures (the hardest Runs N' Poses subset, and the FoldBench protein–DNA targets) and are not comparable with the 68.3% quoted above for the full set.

![OpenBind results and inference-time scaling](figures/fig5_openbind_scaling.png)

*图源 / Source: Wang, Dilip, Susskind & Bautista, [arXiv:2612.08478](https://arxiv.org/abs/2612.08478), Figure 5, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), cropped.*

**图 5 怎么读。** (a) OpenBind：深色实心要求 RMSD ≤ 2 Å、PB-valid 且 lDDT-PLI ≥ 0.8，浅色斜纹延伸只要求 RMSD ≤ 2 Å 且 PB-valid；论文把这张图标为 top-25 成功率，SimpleFold2 在此用步长尺度 1.0（其余基准用 1.5）。(b)(c) 推理时间缩放（(b) 是 Runs N' Poses 中口袋相似度低于 40 的最难子集，(c) 是 FoldBench 蛋白–DNA，SimpleFold2 用 100 步采样，所以纵轴与上面全量 Runs N' Poses 的 68.3% 不可直接比）：横轴是每个靶标的墙钟时间（对数坐标），空心是 oracle，实心是模型按自己的置信度选出的 ranked。在同样的墙钟预算下 SimpleFold2 的 oracle 高于 ESMFold2 和 OpenFold3-p2，但它自己的 ranked 曲线几乎不随采样数上升；换成 ESMFold2 的置信头排序（浅蓝）后曲线才抬高（(b) 里随采样数从约 33% 升到 36.4%，(c) 里整体高出约 3 点，自身也几乎是平的）。这就是上文说的“排序才是瓶颈”。

**EN** · **Reading Fig. 5.** (a) OpenBind: the dark solid part requires RMSD ≤ 2 Å, PB-valid and lDDT-PLI ≥ 0.8, the light hatched extension only RMSD ≤ 2 Å and PB-valid; the paper labels the panel top-25 success, and SimpleFold2 is sampled there with step scale 1.0 (1.5 elsewhere). (b)(c) Inference-time scaling ((b) is the hardest Runs N' Poses subset, pocket similarity below 40, and (c) FoldBench protein–DNA, with SimpleFold2 at 100 sampling steps, so the y-axes are not comparable with the 68.3% of the full Runs N' Poses set quoted above): the x-axis is wall-clock per target (log scale), hollow markers are the oracle and filled ones the sample the model picks with its own confidence (ranked). At an equal wall-clock budget SimpleFold2's oracle is above ESMFold2's and OpenFold3-p2's, but its own ranked curve barely rises with more samples; it is lifted only when ESMFold2's confidence head does the ranking (light blue; in (b) it climbs from about 33% to 36.4% as samples are added, in (c) it sits about 3 points higher and is itself nearly flat). That is the point made above, that the bottleneck is ranking, not sampling.

---

## 2. 仓库结构 · Repository layout

```text
simplefold2/
├── cli.py                  simplefold2 predict 的命令行 · the CLI
├── predict.py              端到端编排：查询 → 特征 → 采样 → mmCIF · orchestration
├── processor.py            坐标归一化、手性聚合、pLM 层状态暂存 · model-side preprocessing
├── geometry.py             只有一个 center_coords · masked centring, nothing else
├── data/
│   ├── query.py            JSON / FASTA 查询的解析与校验 · query parsing and validation
│   ├── ccd.py              CCD 查表、SMILES→CCD、RDKit 构象 · CCD lookups and conformers
│   ├── build.py            查询 → 无坐标的 AtomArray · query to input structure
│   ├── transforms.py       SF2 自己的 atomworks 变换（参考构象、手性、键图拉普拉斯）· SF2's own atomworks transforms
│   ├── featurize.py        特征流水线的装配 · the featurization pipeline
│   ├── msa.py              a3m/Stockholm 读取、抽样、E1 上下文与分词 · a3m/Stockholm reading, sampling, E1 context
│   └── msa_server.py       ColabFold MMseqs2 服务端查询 · the public MSA server
├── model/
│   ├── build.py            受限的 _target_ 实例化（下载的配置不能导入任意东西）· restricted `_target_` instantiation (downloaded configs cannot import arbitrary code)
│   ├── registry.py         已发布权重的下载与校验 · released weights
│   ├── sf2.py              SF2Model：架构 + 冻结 pLM + processor + sampler · architecture + frozen pLMs + processor + sampler
│   ├── flow_transformer.py 去噪器主体 BioMoleculeFlowTransformer · the denoiser proper
│   ├── trunks.py           HomogenTrunk：同构块堆叠 + 块局部注意力 · identical blocks + block-local attention
│   ├── blocks.py           DiTBlock（adaLN-Zero）与 TransformerBlock · DiTBlock (adaLN-Zero) and TransformerBlock
│   ├── layers.py           注意力、SwiGLU、RMSNorm、FlexAttention 局部掩码 · attention, SwiGLU, RMSNorm, FlexAttention mask
│   ├── pos_embed.py        FourierEncoding 与 NDimRoPE（轴向旋转位置编码）· FourierEncoding and NDimRoPE (axial RoPE)
│   ├── output_module.py    adaLN 调制的最终速度投影 · adaLN-modulated velocity projection
│   ├── sampler.py          AF3 Algorithm 18 + 速度场↔EDM 去噪器的精确换元 · exact velocity-to-EDM change of variables
│   ├── plm/                ESMC-6B、E1-600M 与它们的融合 · ESMC-6B, E1-600M and their fusion
│   └── mlx/                上面这些的 MLX 版本（Apple silicon）· MLX versions of the above
├── confidence/
│   ├── head.py             置信头：自建 rank-64 成对轨道 + 三角乘性更新 · confidence head with its own rank-64 pair track + triangle updates
│   ├── scorer.py           ConfidenceScorer：在 t=1 上重跑主干并打分 · re-runs the trunk at t=1 and scores
│   ├── metrics.py          pTM / ipTM / 排序分 / 冲突 / gPDE / 界面加权指标 · ranking score, clash, interface-weighted scores
│   ├── rasa.py             相对可及表面积 · relative accessible surface area
│   └── mlx/                MLX 版本 · MLX version
├── io/cif.py               写 mmCIF（保留链 id 与全部化学键）· writes mmCIF, keeping chain ids and all bonds
└── configs/                六个模型配置（155M / 410M / 850M / 3B / 3B-PDB-only / confidence）· six model configs
```

**没有训练代码。** 整个包里没有损失函数、没有优化器、没有反向传播——它是纯推理发行版。这一点对下面第 5 节很关键。

**EN** · **There is no training code.** The package contains no loss, no optimizer and no backward pass: it is an inference-only release. That matters for §5.

---

## 3. 一次预测的完整路径 · One prediction, end to end

```mermaid
flowchart TD
    Q["查询 JSON/FASTA<br/>query file"] --> V["validate<br/>data/query.py"]
    V --> B["build_structure<br/>data/build.py<br/>→ 无坐标 AtomArray<br/>AtomArray without coordinates"]
    B --> F["featurize<br/>data/featurize.py<br/>23 个变换<br/>23 transforms"]
    F --> M["model_inputs<br/>→ base<br/>特征字典<br/>feature dict"]
    M --> MSA["predict.py::resolve_msas（每个查询一次 · once per query）<br/>+ data/msa.py::sample_msa_inputs（每个 seed 一次 · once per seed）"]
    MSA --> P1["ESMC-6B 一次<br/>once per target<br/>predict.py::_plm"]
    P1 --> P2["E1-600M 每个 seed 一次<br/>once per seed<br/>（MSA 抽样随 seed 变）<br/>the MSA draw varies with the seed"]
    P2 --> S["sampler.sample<br/>200 步<br/>Karras 梯子<br/>200 steps, Karras ladder"]
    S --> D["每步 · every step:<br/>BioMoleculeFlowTransformer<br/>→ predict_velocity"]
    D --> S
    S --> W["write_structure → mmCIF<br/>io/cif.py"]
    S -.-> C["可选 · optional:<br/>ConfidenceScorer<br/>t=1 重跑主干 +<br/>置信头<br/>trunk re-run at t=1<br/>+ confidence head"]
    C -.-> W
```

逐步说明（对应 [`predict.py::Predictor.run_query`](../simplefold2/predict.py)）：

1. **解析与校验**（`data/query.py`）。链 id、分子类型、CCD 码／SMILES、共价键对、MSA 路径、seed。
2. **搭结构**（`data/build.py::build_structure`）。用 atomworks 把每条链展开成化学组分：聚合物按序列、配体按 CCD 码或 RDKit 构象。聚合物原子**没有坐标**（置 0）；CCD 配体保留理想坐标，SMILES 配体保留 RDKit 构象——配体的立体化学就靠这些坐标传给模型。
3. **特征化**（`data/featurize.py::build_pipeline`，23 个变换）。去氢、去末端氧、把 AlphaFold3 排除名单上的聚合物残基映射到标准残基或逐原子化、原子化非聚合物、token 级编码、参考构象特征、原子↔token 映射、RDKit 手性中心与 R/S 标签、键图邻接、转 torch、参考特征 one-hot、**键图拉普拉斯特征向量**、ESMC 用的序列、每链全序列与索引映射。
4. **MSA**（`predict.py::resolve_msas` 与 `data/msa.py`）。`--msa-mode` 决定每条蛋白链用文件里的 MSA、单序列，还是去 ColabFold 服务器查（每个查询解析一次）。每个 seed 独立抽 $`n_{\text{msa}}=8`$ 行，去掉 gap 后拼成逗号分隔的上下文串，再和查询序列一起给 E1 分词。
5. **语言模型**。ESMC 每个靶标跑一次（与 seed 无关）；E1 每个 seed 跑一次（MSA 抽样随 seed 变）。两者输出的是**每一层的原始隐藏状态**，层混合留给架构做。
6. **采样**（`model/sampler.py`）。200 步，见 §4.7。第一步的编码主干输出被缓存，后面 199 步复用。
7. **置信度**（可选，`confidence/`）。在 $`t=1`$ 的预测坐标上重跑一次主干，把编码隐状态、流主干隐状态和预测的 token 间距离喂给置信头。
8. **写文件**（`io/cif.py`）。mmCIF，保留查询里的链 id 和全部化学键；有置信度时 B-factor 列是逐原子 pLDDT。

**EN** · Step by step, following [`predict.py::Predictor.run_query`](../simplefold2/predict.py): (1) parse and validate the query; (2) build an atomworks `AtomArray` in which polymer atoms have **no** coordinates while CCD ligands keep their ideal coordinates and SMILES ligands their RDKit conformer — that is how ligand stereochemistry reaches the model; (3) run the 23-transform featurization pipeline (hydrogen and terminal-oxygen removal; mapping the polymer residues on AlphaFold3's exclusion list to standard residues or to per-atom tokens; atomization of non-polymers; token-level encoding; reference-conformer features; the atom-to-token map; RDKit chiral centres and R/S labels; bond-graph adjacency; conversion to torch; one-hot reference features; the **bond-graph Laplacian eigenvectors**; the sequence for ESMC; per-chain full sequences and index maps); (4) resolve the MSAs once per query (`predict.py::resolve_msas`) according to `--msa-mode` (from file, single sequence, or the ColabFold server) and, independently for each seed, draw 8 rows from them (`data/msa.py`), drop the gaps, join them into a comma-separated context and tokenize it together with the query sequence for E1; (5) run ESMC once per target and E1 once per seed, both returning the raw per-layer hidden states; (6) run the 200-step sampler, caching the encoding-trunk latent after the first step and reusing it for the other 199; (7) optionally rerun the trunk at $`t=1`$ on the prediction and feed the confidence head the encoding latent, the flow-trunk latent and the predicted token-to-token distances; (8) write mmCIF with the query's chain ids, all bonds, and per-atom pLDDT in the B-factor column.

---

## 4. 逐组件拆解 · Component by component

下面的维度都用 SimpleFold2-3B（`configs/sf2_3b.yaml`，论文 Table 3 的 XL 列）。

**EN** · All dimensions below are those of SimpleFold2-3B (`configs/sf2_3b.yaml`, the XL column of the paper's Table 3).

### 4.1 蛋白语言模型与层混合 · The pLMs and the layer mix

两个冻结模型，规格在 [`model/plm/dims.py`](../simplefold2/model/plm/dims.py)：

| 模型 · model | 隐藏维 · dim | 暴露的层数 · layers |
|---|---|---|
| `E1-600m_msa` | 1280 | 31 |
| `esmc_6b_fullseq` | 2560 | 81 |

每个模型的所有层用一个**学出来的 softmax 权重**混成一个向量；融合时每个模型的结果先各自在 fp32 下做 RMS 归一化，再沿通道拼接（[`flow_transformer.py::_combine_esm_layers`](../simplefold2/model/flow_transformer.py)）：

```math
e^{(\kappa)}=\mathrm{RMSNorm}\!\left(\sum_{l=1}^{n^{(\kappa)}_{\text{lay}}}\mathrm{softmax}\!\big(\mathrm{logit}^{(\kappa)}\big)_l\, h^{(\kappa)}_l\right),\qquad
\mathrm{esm\_s}=\big[e^{(1)};e^{(2)}\big]\in\mathbb R^{T\times 3840}
```

论文（§3.1）只说"a learned weighted sum over hidden states"，**那一步 RMS 归一化是代码独有的**，而且只在融合多个 pLM 时才做。

**EN** · Two frozen models. The hidden states of all layers of each are mixed by a learned softmax weight; when several pLMs are fused each mix is RMS-normalised in fp32 before the concatenation, giving 3840 channels per token. The paper (§3.1) describes only the learned weighted sum — **the RMS normalisation is in the code only**, and only on the fused path.

### 4.2 编码主干 · The encoding trunk

残基级输入特征（[`flow_transformer.py::_encoder_forward`](../simplefold2/model/flow_transformer.py)）：

```math
\underbrace{37}_{\text{5 类型标志 + 32 restype}}+\underbrace{3840}_{\mathrm{esm\_s}}+\underbrace{256}_{\text{键图拉普拉斯}}+\underbrace{4}_{\text{R/S 手性}}=4137\ \xrightarrow{\ \text{Linear}+\text{LayerNorm}\ }\ 2048
```

然后是 20 个**无条件**的 `TransformerBlock`（pre-norm、QK-RMSNorm、SwiGLU、轴向 RoPE，没有 adaLN）。因为块本身不吃条件，传进去的 `c=c_emb` 被 `**kwargs` 静默丢弃——这正是论文说的"encoder is independent of $`t`$ and is amortized across timesteps"，也是采样器敢缓存它的原因。

**EN** · 4137 residue-level channels projected to 2048, then 20 **unconditioned** `TransformerBlock`s (pre-norm, QK-RMSNorm, SwiGLU, axial RoPE, no adaLN). The `c=c_emb` passed in is silently swallowed by `**kwargs`, which is exactly the paper's "encoder is independent of $`t`$ and is amortized across timesteps" and is why the sampler can cache its output.

### 4.3 原子编码器、token 池化、流主干、原子解码器 · Atom encoder, token pooling, flow trunk, atom decoder

原子级输入特征（同一文件 `_atom_flow_encoder_forward`）：

```math
\begin{gathered}
\underbrace{768}_{\text{Fourier}(x_t)}+\underbrace{768}_{\text{Fourier}(\mathrm{ref\_pos})}+\underbrace{256}_{\text{Fourier}(\text{token 索引})}+\underbrace{425}_{\text{元素/电荷/原子名/标志}}=2217\\
\xrightarrow{\ \text{Linear}+\text{LN}\ }2048\ \xrightarrow{\ \text{down}\ }768
\end{gathered}
```

其中 425 = 37（从 token 广播来的类型特征）+ 128（原子序数 one-hot）+ 256（原子名 4 字符 × 64 one-hot）+ 4（电荷、参考掩码、resolved 掩码、是否原子化）。

- **原子编码器**：2 个 DiTBlock，块局部注意力（32 查询块 / 128 键窗口）。
- **token 池化**：按 `atom_to_token` 做**均值**池化（`atom_to_token / atom_to_token.sum(1)`），得到 token 级隐状态。
- **自条件**：若有上一步的干净估计，取每个 token 代表原子的坐标做 Fourier 编码，拼到 token 隐状态上再投影回去（没有估计时拼零）。
- **与编码器拼接**：`[flow_latent, encoding_latent]` 沿通道拼成 4096，再投影回 2048——这就是论文说的 in-channel concatenation。
- **流主干**：28 个 DiTBlock，adaLN-Zero 条件来自 $`\mathrm{emb}`$（即代码里的 `c_emb`：时间编码 $`\varphi(t)`$ 经无偏置 Linear 和 LayerNorm 投到 2048 维，再加上长度条件 $`\mathrm{LN}(\mathrm{Linear}(\log T))`$，见 §4.4 与 §8.1 第 1 条）。
- **原子解码器**：token 隐状态按 `atom_to_token` 散回原子，**加上**原子编码器的长跳连接，降到 768，过 6 个 DiTBlock，最后由 `AdaLNOutputModule` 输出 3 维速度。

SwiGLU 的实际宽度不是 `4 × hidden`：[`layers.py::SwiGLUFeedForward`](../simplefold2/model/layers.py) 先乘 $`2/3`$ 再向上取整到 256 的倍数，所以 3B 的 FFN 隐藏维是 **5632**（而非 8192）。

**EN** · 2217 atom-level channels (768 + 768 + 256 Fourier features of position, reference position and token index, plus 425 = 37 token features broadcast from the token + 128 atomic-number one-hot + 256 atom name as 4 characters × 64 one-hot + 4 flags for charge, reference mask, resolved mask and atomized) to 2048 and down to 768; a 2-block atom encoder with block-local attention; **mean** pooling onto tokens; optional self-conditioning concatenated onto the token latent; in-channel concatenation with the encoder latent (4096 → 2048); a 28-block adaLN-Zero flow trunk conditioned on $`\mathrm{emb}`$ (the code's `c_emb`: the time encoding $`\varphi(t)`$ after a bias-free Linear and a LayerNorm to 2048 channels, plus the length term $`\mathrm{LN}(\mathrm{Linear}(\log T))`$, see §4.4 and §8.1 item 1); and a 6-block atom decoder fed by a long skip connection from the atom encoder, ending in an adaLN-modulated projection to the 3-D velocity. The SwiGLU width is not `4 × hidden`: it is multiplied by $`2/3`$ and rounded up to a multiple of 256, so the 3B FFN hidden size is **5632**, not 8192.

### 4.4 位置编码 · Positional encodings

**Fourier 编码**（[`pos_embed.py::FourierEncoding`](../simplefold2/model/pos_embed.py)）。每个输入轴独立地用一组频率编码：

```math
\begin{gathered}
f_k=\exp\!\left(-\frac{k\log P}{K}\right),\quad k=0,\dots,K-1\\
\varphi(u)=\big[\sin(u f_0),\dots,\sin(u f_{K-1}),\ \cos(u f_0),\dots,\cos(u f_{K-1})\big]
\end{gathered}
```

三处用到，周期 $`P`$ 各不相同：坐标 $`P=20`$、token 索引 $`P=2000`$、时间 $`P=10`$，都用 $`K=128`$。时间编码后面还接一个无偏置 Linear + LayerNorm 投到 2048。

**轴向 RoPE**（`pos_embed.py::NDimRoPE`）。每个注意力头的 64 维被平分给 4 个位置轴，每轴 16 维（8 个复数对），各用自己的底数做标准 1-D RoPE，再拼成一个长度 32 的复旋转向量，乘到 q 和 k 上。两套轴：

| 位置 · where | 4 个轴 · axes | 底数 · bases |
|---|---|---|
| 编码主干 + 流主干 | `residue_index`, `entity_id`, `asym_id`, `sym_id` | 2000, 10, 10, 10 |
| 原子编码器 + 原子解码器 | `ref_space_uid`, 参考构象的 `x`、`y`、`z` | 2000, 20, 20, 20 |

论文（§3.1 Featurization）只提到第一套。**第二套——用参考构象的连续笛卡尔坐标做旋转位置编码——论文没有写**，而且 `ref_pos` 在进来之前已经被 `processor.ref_scale = 5.0` 除过，所以旋转角的单位是 5 Å。

**EN** · Fourier features with period 20 for coordinates, 2000 for token indices and 10 for time, 128 bands each; the time encoding is followed by a bias-free Linear + LayerNorm to 2048. Axial RoPE splits each 64-dim head evenly over four positional axes, 16 dims (8 complex pairs) each, with a standard 1-D RoPE per axis at its own base; the four are concatenated into one length-32 complex rotation vector applied to q and k. The residue trunks rotate by `(residue_index, entity_id, asym_id, sym_id)` with bases 2000/10/10/10, as the paper describes. The atom trunks rotate by `(ref_space_uid, x, y, z)` of the **reference conformer** with bases 2000/20/20/20 — **the paper does not mention this second set**, and `ref_pos` has already been divided by `ref_scale = 5.0`, so the rotation angle is in units of 5 Å.

### 4.5 配体：键图拉普拉斯与手性 · Ligands

论文的做法是对键图拉普拉斯做特征分解，取最小的 $`n_{\text{eig}}`$ 个特征向量做 token 特征（论文把这个个数记作 $`k`$，没有给出它的值，也没有说是否跳过常向量，「非零」和 256 是代码的选择；这里改记 $`n_{\text{eig}}`$，对应代码里的 `n_eigenfuncs`，让 $`k`$ 只作 Fourier 频带指标）。代码（[`data/transforms.py::GraphLaplacian`](../simplefold2/data/transforms.py)）解的是**广义**问题：

```math
\mathrm{Lap}\,\psi=\mu\,\big(\mathrm{Deg}+10^{-2}I\big)\,\psi,\qquad \mathrm{Lap}=\mathrm{Deg}-\mathrm{Adj},\qquad \psi\ \text{按}\ \sqrt{n}\ \text{缩放}
```

其中 $`\mathrm{Adj}`$ 是 token 间的键邻接（排除自环和两个聚合物 token 之间的键），$`\mathrm{Deg}`$ 是度矩阵；$`10^{-2}I`$ 只加在右端的度矩阵上防止奇异，$`\mathrm{Lap}`$ 里的度不加。每个 entity 单独解（$`n`$ 是它的图的节点数，即 token 数），取第 2 到第 257 个特征向量（跳过常数向量），$`n_{\text{eig}}=256`$。

**手性**。除了拉普拉斯，代码还给每个 token 加了 4 维 one-hot `[no_chiral, R, S, mixed]`（[`processor.py::aggregate_chirality_to_tokens`](../simplefold2/processor.py)），默认只对配体 token 生效（蛋白／核酸的立体化学已经在 `restype` 里）。**论文没有提这个特征。**

**EN** · The paper eigendecomposes the bond-graph Laplacian and keeps its $`k`$ lowest eigenvectors, giving neither the value of $`k`$ nor whether the constant one is skipped ("non-zero" and 256 are the code's choices; the count is written $`n_{\text{eig}}`$ here, as `n_eigenfuncs` in the code, so that $`k`$ stays the Fourier band index); the code solves the **generalised** problem $`\mathrm{Lap}\,\psi=\mu\,(\mathrm{Deg}+10^{-2}I)\,\psi`$ per entity, where $`\mathrm{Adj}`$ is the token-to-token bond adjacency without self-loops and without bonds between two polymer tokens, with $`10^{-2}I`$ added only to the degree matrix on the right, to keep it non-singular (the degrees inside $`\mathrm{Lap}`$ are plain). It keeps eigenvectors 2…257 (skipping the constant one, so 256 of them) and scales them by $`\sqrt{n}`$, with $`n`$ the number of tokens in the entity's graph. On top of that the code adds a 4-d one-hot chirality feature `[no_chiral, R, S, mixed]` per token, for ligand tokens only by default (the stereochemistry of proteins and nucleic acids is already in `restype`) — **a feature the paper does not mention**.

### 4.6 自条件 · Self-conditioning

论文：每步把模型自己对干净结构的估计 $`\hat x=x_t+(1-t)v_\theta`$ 喂回去，只保留每个 token 代表原子的一个坐标，用同一套 Fourier 编码后拼到进入流主干的 token 隐状态上；训练时 90% 的步用它、10% 用空输入；推理时免费——上一积分步的去噪输出就是下一步的估计，只有第一步用空输入。

代码完全照做（`sampler.py` 与 `flow_transformer.py::_apply_self_cond`），并且多了两点：喂回去之前先**按掩码去心**（`center_coords`），以及一个可选的时间窗 `self_cond_t_min` / `self_cond_t_max`（发布的配置里是 `0.0` / `null`，即全程开启）。没有估计时拼的是**零向量**而不是跳过投影，所以有无估计走的是同一条学到的变换。

**EN** · The paper feeds the model its own clean estimate $`\hat x=x_t+(1-t)v_\theta`$ at every step, keeping one coordinate per token (its representative atom), Fourier-embedding it with the same encodings and concatenating it onto the token latent that enters the flow trunk; in training it is used on 90% of the steps and replaced by an empty input on the other 10%, and at inference it is free, since the denoised output of one integration step is the estimate for the next, with only the first step using the empty input. The code follows the paper exactly, with two additions: the estimate is **centred** before being fed back, and there is an optional window on the flow time (`0.0` / `null` in the released configs, i.e. always on). With no estimate the concatenated block is **zeros** rather than skipping the projection, so the latent goes through the same learned transform either way.

### 4.7 采样器 · The sampler

论文附录 B 和 [`model/sampler.py`](../simplefold2/model/sampler.py) 一字不差地对得上。噪声阶梯是 AlphaFold3 的 Karras 梯子，单位是 $`\sigma_{\text{data}}=16`$ Å 的倍数：

```math
\sigma_i=\left(\sigma_{\max}^{1/\rho}+\frac{i}{N}\Big(\sigma_{\min}^{1/\rho}-\sigma_{\max}^{1/\rho}\Big)\right)^{\!\rho},\qquad \sigma_N\equiv 0
```

$`N=200`$、$`\sigma_{\max}=160`$、$`\sigma_{\min}=4\times10^{-4}`$、$`\rho=7`$。阶梯在 float64 里算，因为 7 次幂会把 $`160\to4\times10^{-4}`$ 这个跨度上的舍入放大。

**速度场怎么当成 EDM 去噪器。** 这是全仓库最漂亮的一处换元。方差爆炸态 $`x\approx x_1+\sigma\varepsilon`$ 与流插值 $`x_t=t x_1+(1-t)\varepsilon`$ 之间有精确对应：

```math
t=\frac{1}{1+\sigma},\qquad y=t\,x,\qquad D(x;\sigma)=y+(1-t)\,v_\theta(y,t)
```

因为 $`t\,x=\frac{x_1+\sigma\varepsilon}{1+\sigma}=t\,x_1+(1-t)\varepsilon`$。所以网络**永远只在尺度为 1 的 $`y`$ 上求值**，即使 $`\sigma=160`$（实际噪声 2560 Å）也不会数值爆炸。

**一步更新**（`sampler.py::sample`）：

```math
\begin{gathered}
x\leftarrow \mathrm{centre}(x),\qquad
\gamma_i=\gamma_0\,\mathbb 1\!\left[\sigma_{i+1}>\gamma_{\min}/\sigma_{\text{data}}\right],\qquad
\hat\sigma_i=(1+\gamma_i)\,\sigma_i\\[2pt]
\tilde x_i=x+\lambda\sqrt{\hat\sigma_i^2-\sigma_i^2}\;\varepsilon_i,\qquad
\dot x_i=\frac{\tilde x_i-D(\tilde x_i;\hat\sigma_i)}{\hat\sigma_i},\qquad
x_{i+1}=\tilde x_i+\eta\,(\sigma_{i+1}-\hat\sigma_i)\,\dot x_i
\end{gathered}
```

默认 $`\gamma_0=0.8`$、$`\gamma_{\min}=1`$ Å、$`\lambda=1.003`$、$`\eta=1.5`$。把 $`D`$ 展开可以验证它与论文式 B.2 完全一致：

```math
\tilde x-D=(1-t)\,(\tilde x-v_\theta)=\frac{\hat\sigma}{1+\hat\sigma}(\tilde x-v_\theta)
\ \Longrightarrow\ x_{i+1}=\tilde x_i+\eta\,\frac{\sigma_{i+1}-\hat\sigma_i}{1+\hat\sigma_i}\big[\tilde x_i-v_\theta(t_i\tilde x_i,t_i)\big]
```

两个值得记住的细节：$`\gamma`$ 的开关看的是**下一级** $`\sigma_{i+1}`$ 而不是当前级（AF3/Protenix 的写法，与 EDM 原文不同），所以每条轨迹的尾段是确定性的；churn 噪声**无条件**采样（即使 $`\gamma=0`$ 乘出来是 0），这样换不换 churn，RNG 流都一样，seed 可复现。

**EN** · The ladder, the churn corrector and the $`\eta`$-scaled Euler step match the paper's Appendix B exactly; expanding $`D`$ recovers Eq. B.2 term by term. The ladder is AlphaFold3's Karras ladder in multiples of $`\sigma_{\text{data}}=16`$ Å with $`N=200`$, $`\sigma_{\max}=160`$, $`\sigma_{\min}=4\times10^{-4}`$ and $`\rho=7`$, computed in float64 because the 7th power amplifies rounding over the span from 160 to $`4\times10^{-4}`$; the churn defaults are $`\gamma_0=0.8`$, $`\gamma_{\min}=1`$ Å and $`\lambda=1.003`$, with $`\eta=1.5`$. The change of variables is the elegant part: because $`t\,x=t\,x_1+(1-t)\varepsilon`$, the network is only ever evaluated on unit-scale $`y`$, even at $`\sigma=160`$ (2560 Å of actual noise). Two details worth keeping: the churn gate reads the **next** sigma rather than the current one (as AF3 and Protenix do, unlike the original EDM), so the tail of every trajectory is deterministic; and the churn noise is drawn unconditionally, so the RNG stream — and therefore the seed — is the same whether or not churn is active.

$`\sigma_N\equiv0`$ 配上 $`\eta=1`$ 时，最后一步正好落在去噪器输出上；实际用的是 $`\eta=1.5`$，所以最后一步是**过冲**的——这是 AlphaFold3 的既定行为，不是 bug。注意 $`\eta`$ 以及 `num_timesteps`、`s_max`、`s_min`、`rho`、`gamma_0`、`gamma_min`、`noise_scale` 都来自 `SimpleFoldSampler.__init__` 的默认值：五个结构模型配置的 `sampler:` 段（置信模型的配置没有这一段）只写了 `sigma_data`、`use_self_cond`、`self_cond_t_min`、`self_cond_t_max`、`CoM`，其中只有 `use_self_cond` 真正改变了默认（`build_sampler` 也把它默认设为打开，配置里写明的值优先）。

**EN** · With $`\sigma_N\equiv0`$ and $`\eta=1`$ the last update would land exactly on the denoiser output; the value actually used is $`\eta=1.5`$, so it overshoots. That is AlphaFold3's documented behaviour, not a defect. Note that $`\eta`$ — like `num_timesteps`, `s_max`, `s_min`, `rho`, `gamma_0`, `gamma_min` and `noise_scale` — comes from the defaults of `SimpleFoldSampler.__init__`, not from the configs: the `sampler:` section of the five structure configs (the confidence config has none) sets only `sigma_data`, `use_self_cond`, `self_cond_t_min`, `self_cond_t_max` and `CoM`, and of those only `use_self_cond` differs from the default (`build_sampler` also defaults it to on, and a value written in the config wins).

![Integrator ablation](figures/fig10_integrator.png)

*图源 / Source: Wang, Dilip, Susskind & Bautista, [arXiv:2612.08478](https://arxiv.org/abs/2612.08478), Figure 10, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), cropped.*

论文比较了四种积分器（混合 SDE、纯 ODE、低温 ODE、AF3 积分器），AF3 的在大多数类别上并列最好或更好，所以成了默认。

**EN** · The paper compares a mixed SDE, a plain ODE, a low-temperature ODE and the AF3 integrator; the AF3 one matches or beats the others on most categories, which is why it is the default.

### 4.8 置信模块 · The confidence module

SimpleFold2 的主干没有成对轨道，所以置信头**自己造一个**（[`confidence/head.py`](../simplefold2/confidence/head.py)）：

```math
z_{ij}=A\,h^{\text{head}}_i+B\,h^{\text{head}}_j+W\,\mathrm{onehot}\big(\mathrm{bin}\lVert r_i-r_j\rVert\big),\qquad z\in\mathbb R^{T\times T\times 64}
```

$`h^{\text{head}}`$ 由编码主干隐状态（先裁剪到 $`\pm512`$ 再 LayerNorm）与 $`t=1`$ 时的流主干隐状态拼接投影而来，$`r_i`$ 是 token $`i`$ 的代表原子的预测位置；距离分箱用 `torch.arange(3.25, 52.0, 1.25)` 给出 39 个边界（3.25…50.75，右端开），因此是 40 个箱。然后 4 个块，每块：

1. 用 $`z`$ 投出每个注意力头的偏置，跑一个成对偏置的 token 级 Transformer 块；
2. 用更新后的 $`h^{\text{head}}`$ 做外和更新 $`z`$；
3. 两次三角乘性更新（outgoing 与 incoming）；
4. 一个成对过渡（pair transition）。

三角乘性更新就是 AlphaFold2 的 Algorithm 11/12：

```math
\begin{gathered}
\bar z=\mathrm{LN}(z),\qquad \alpha=\mathrm{sigmoid}(G_\alpha\bar z)\odot V_\alpha\bar z,\qquad \beta=\mathrm{sigmoid}(G_\beta\bar z)\odot V_\beta\bar z\\
z_{ij}\mathrel{+}=\mathrm{sigmoid}(G_o\bar z_{ij})\odot V_o\,\mathrm{LN}\!\Big(\sum_q \alpha_{iq}\odot\beta_{jq}\Big)
\end{gathered}
```

输出 pAE、pDE（对称化后）、distogram（对称化后）和逐原子 pLDDT（论文还列出一个 resolved mask 输出，发布的头没有它）；pLDDT 用的是按"原子在 token 内的序号"索引的权重张量 $`\Omega\in\mathbb R^{24\times 2048\times 50}`$（AlphaFold3 的做法）。

论文明说这个模块不是工作重点、可能次优。§1.3 的 oracle-vs-ranked 差距就是它的代价。

**EN** · Because the trunk has no pair track, the head builds its own rank-64 one from an outer sum of the trunk latents (the encoding-trunk latent clipped to $`\pm512`$ and layer-normalised, concatenated with the flow-trunk latent at $`t=1`$) plus a binned embedding of the distance between the predicted representative-atom positions $`r_i`$ and $`r_j`$ of two tokens (3.25 to 52.0 Å in 1.25 Å steps; `torch.arange(3.25, 52.0, 1.25)` gives 39 boundaries and so 40 bins), then runs four blocks of pair-biased token attention, an outer-sum pair update, outgoing and incoming triangle multiplicative updates (AlphaFold2's Algorithms 11 and 12), and a pair transition. It emits pAE, symmetrised pDE and distogram, and per-atom pLDDT from a 24 × 2048 × 50 weight tensor indexed by the atom's position within its token (AlphaFold3's approach); the paper also lists a resolved-mask output, which the released head does not have. The paper itself says this module is not the focus of the work and may be suboptimal; the oracle-versus-ranked gap in §1.3 is what that costs.

**排序用的指标**（[`confidence/metrics.py`](../simplefold2/confidence/metrics.py)）。pTM 与 ipTM 用 TM 分的标准归一化：

```math
d_0(n)=1.24\,\big(\max(n,19)-15\big)^{1/3}-1.8,\qquad
\mathrm{tm}_b=\frac{1}{1+(d_b/d_0)^2}
```

```math
\mathrm{pTM}=\max_{i\in F}\ \frac{1}{\lvert F\rvert}\sum_{j\in F}\sum_b p_{ij}(b)\,\mathrm{tm}_b
```

其中 $`p_{ij}(b)`$ 是以 token $`i`$ 为参考帧时，token $`j`$ 的 PAE 落在第 $`b`$ 个 bin 的预测概率，$`d_b`$ 是该 bin 的中心距离，$`F`$ 是有 frame 的 token 的集合。ipTM 把内层求和限制到**不同链**的 token。AlphaFold3 的排序分：

```math
\mathrm{ranking\_score}=0.8\,\mathrm{ipTM}+0.2\,\mathrm{pTM}+0.5\,\mathrm{fraction\_disordered}-100\,\mathbb 1[\text{clash}]
```

只有一条链有 frame 时，$`0.8\,\mathrm{ipTM}+0.2\,\mathrm{pTM}`$ 这一项换成 pTM，disorder 与 clash 两项仍照加。

**注意：论文报告结果时并不用这个完整式子。** 上式是 AlphaFold3 的排序分，也是 `compute_ranking_score` 实现的那个；论文各表的 ranked 数字用的是 FoldBench 界面 $`0.8\,\mathrm{ipTM}+0.2\,\mathrm{pTM}`$、蛋白–配体 $`-\mathrm{ipDE}`$、单体 pLDDT（§4.3），以及 Runs N' Poses 的配体–蛋白链对 ipTM（§4.2）。这四种规则代码里没有现成实现，但所需分项都在输出的 JSON 里。

另外还有全局 pDE（按接触概率加权的期望距离误差）和 Boltz-2 的界面加权 pLDDT / pDE：

```math
\mathrm{gPDE}=\frac{\sum_{ij}\mathrm{contact}_{ij}\,\mathrm{pde}_{ij}}{\sum_{ij}\mathrm{contact}_{ij}},\qquad
\mathrm{complex\_ipLDDT}=\frac{\sum_a \omega_{\tau(a)}\,\mathrm{pLDDT}_a}{\sum_a \omega_{\tau(a)}}
```

$`\tau(a)`$ 是原子 $`a`$ 所在的 token；token 权重 $`\omega`$：配体 20、处于界面（与别链 token 距离 < 8 Å）10、其余 1；配体权重优先。这套权重只用于 complex_ipLDDT；complex_ipDE 则是跨链 token 对上按接触概率加权的 pDE。

**EN** · pTM and ipTM use the standard TM normalisation, where $`p_{ij}(b)`$ is the predicted probability that the PAE of token $`j`$, seen from token $`i`$'s frame, falls in bin $`b`$, $`d_b`$ is the centre distance of that bin and $`F`$ the set of tokens that have a frame, ipTM restricting the inner sum to tokens of other chains; the ranking score is AlphaFold3's, and when a single chain has a frame pTM replaces the ipTM/pTM mix while the disorder and clash terms still apply. **The paper did not rank its reported results with that full formula**: FoldBench interfaces use $`0.8\,\mathrm{ipTM}+0.2\,\mathrm{pTM}`$, protein–ligand uses $`-\mathrm{ipDE}`$ and monomers use pLDDT (§4.3), while Runs N' Poses uses ligand–protein chain-pair ipTM (§4.2). None of those four rules has a ready-made implementation here, though every term they need is in the confidences JSON. gPDE is the contact-probability-weighted expected distance error, and Boltz-2's complex ipLDDT weights each atom $`a`$ by $`\omega_{\tau(a)}`$, with $`\tau(a)`$ the token of atom $`a`$: 20 for ligand tokens, 10 for tokens within 8 Å of another chain and 1 otherwise, the ligand weight taking precedence, while complex ipDE is the pDE of inter-chain token pairs weighted by contact probability.

---

## 5. 论文的损失 vs 代码优化的损失 · The loss in the paper vs the loss the code optimises

**本仓库不训练任何东西。** `grep -rniE "loss|backward\(|optimizer" simplefold2` 一行都搜不到。发布的是推理代码加 EMA 权重，所以论文的两个损失项在代码里**没有对应物可以核对**——下面照抄论文，并标明这一点。

**EN** · **This repository trains nothing.** A grep for a loss, a backward pass or an optimizer returns nothing: the release is inference code plus EMA weights, so the paper's two loss terms **have no counterpart in the code to check them against**. They are reproduced here with that caveat.

流匹配项（式 3.1）。该项在重原子上回归，$`N_a`$ 是归一化用的原子计数——论文没有显式定义它，按上下文即重原子数：

```math
\ell_{\mathrm{FM}}=\mathbb E_{x,c,\varepsilon,t}\left[\frac{w(t)}{N_a}\big\lVert v_\theta(x_t,c,t)-v^\star_t\big\rVert^2\right],
\qquad w(t)=t^2+(1-t)^2
```

两处共折叠特有的改动：$`w(t)`$ 把各噪声水平上的速度 MSE 归一到 $`O(1)`$（否则高噪声端主导梯度）；回归目标 $`v^\star_t`$ 是对**加权 Kabsch 对齐后**的真值算的——先做一步估计 $`\hat x=x_t+(1-t)v_\theta`$，把真值对齐到它上面，再回归对齐后的目标，从而去掉误差里的整体刚体运动分量。

平滑 lDDT 项（式 3.2）：

```math
\ell_{\mathrm{lDDT}}=\mathbb E\left[1-\frac{\sum_{i\neq j}\mathbb 1(\delta_{ij}<C_{ij})\,\overline{\mathrm{sigmoid}}\big(\lvert\delta_{ij}-\hat\delta_{ij}\rvert\big)}{\sum_{i\neq j}\mathbb 1(\delta_{ij}<C_{ij})}\right]
```

$`\overline{\mathrm{sigmoid}}(\cdot)`$ 是 0.5、1、2、4 Å 四个阈值上 sigmoid 的平均，即 $`\tfrac14\sum_\xi\mathrm{sigmoid}(\xi-\cdot)`$（$`\xi`$ 依次取这四个阈值），误差越小得分越高（论文式 3.2 把这个平均记作 $`\sigma(\cdot)`$，正文只说它是这四个阈值上 sigmoid 的平均，没有给出具体式子，这里取 AlphaFold3 平滑 lDDT 的形式，并改记以免与噪声水平 $`\sigma`$ 撞号）；邻居截断 $`C_{ij}`$ 与模态有关：含核酸的原子对 30 Å，其余 15 Å（论文的理由是核酸局部比蛋白质核心稀疏）。总目标 $`\ell=\ell_{\mathrm{FM}}+\ell_{\mathrm{lDDT}}`$，两项等权。

训练时间步从一个混合分布抽：以 0.98 的概率取 logit-normal，其 logit 均值 $`m=1.2`$、logit 标准差 $`s=1.5`$（$`\mathcal{LN}(m,s^2)`$），以 0.02 的概率取 $`\mathcal U(0,1)`$，把采样偏向干净端（$`t\to1`$），把容量压在决定原子细节的低噪声段。

**EN** · The flow-matching term (Eq. 3.1) normalises the velocity MSE to $`O(1)`$ at every noise level, so that the high-noise end does not dominate the gradient, and regresses against a weighted-Kabsch-aligned ground truth (aligned to the model's one-step estimate of the clean structure), which removes the global rigid-motion component of the error. The paper does not define $`N_a`$; in context it is the number of heavy atoms the term regresses over. The smooth lDDT term averages four sigmoids at 0.5, 1, 2 and 4 Å (Eq. 3.2 writes that average $`\sigma(\cdot)`$ and says only that it averages four sigmoids at those thresholds, without giving the formula, which here, as in AlphaFold3's smooth lDDT, is $`\tfrac14\sum_\xi\mathrm{sigmoid}(\xi-\cdot)`$ with $`\xi`$ running over the four thresholds, so a smaller error scores higher; it is written $`\overline{\mathrm{sigmoid}}(\cdot)`$ here so that it does not clash with the noise level $`\sigma`$), with a 30 Å neighbour cutoff for nucleic-acid pairs against 15 Å elsewhere, because nucleic acids are locally sparser than protein cores. The total objective is their unweighted sum. Training timesteps come from a mixture: with probability 0.98 a logit-normal with logit mean $`m=1.2`$ and logit standard deviation $`s=1.5`$, uniform otherwise (probability 0.02), which shifts capacity towards the clean end of the path, the low-noise stretch that decides atomic detail.

---

## 6. 论文 ↔ 代码对照表 · Paper ↔ code map

| 论文 · paper | 代码 · code |
|---|---|
| §3.1 架构总览（图 2） | [`model/flow_transformer.py::BioMoleculeFlowTransformer.forward`](../simplefold2/model/flow_transformer.py) |
| §3.1 编码器，与 $`t`$ 无关 | `_encoder_forward` + `trunks.py::HomogenTrunk`（`blocks.py::TransformerBlock`，无 adaLN） |
| §3.1 多 pLM 融合（表 2a） | `_combine_esm_layers`；维度在 `model/plm/dims.py` |
| §3.1 通道拼接式条件（表 2b） | `_residue_flow_forward` 里的 `torch.cat` + `flow_latent_project` |
| §3.1 adaLN 条件解码器 | `blocks.py::DiTBlock` + `layers.py::AdaLNProjector` |
| §3.1 轴向 RoPE | `pos_embed.py::NDimRoPE`；轴见各 config 的 `pos_embedder.base` |
| §3.1 配体键图拉普拉斯 | `data/transforms.py::GraphLaplacian`（`n_eigenfuncs=256`） |
| §3.1 坐标 Fourier 编码 | `pos_embed.py::FourierEncoding`（`coord_embedder`，`max_period=20`） |
| 式 3.1 $`\ell_{\mathrm{FM}}`$ · Eq. 3.1 | **仓库内无实现**（纯推理发行版，见 §5）· **not implemented in this repository** (inference-only release, see §5) |
| 式 3.2 $`\ell_{\mathrm{lDDT}}`$ · Eq. 3.2 | **仓库内无实现 · not implemented in this repository** |
| §3.1 自条件 | `_apply_self_cond` + `sampler.py::SimpleFoldSampler.sample` 末尾 |
| §3.1 时间步分布 · timestep distribution | **仓库内无实现**（只在训练时用到）· **not implemented in this repository** (used in training only) |
| §3.1 / 附录 B 推理采样器 | `model/sampler.py::SimpleFoldSampler` |
| 式 B.2 一步更新 | `sampler.py::sample` 的 churn + Euler 两行 |
| 附录 B Karras 梯子 | `sampler.py::karras_sigmas` |
| 附录 B 低温 ODE（式 B.3）· Appendix B low-temperature ODE (Eq. B.3) | **仓库内无实现**（论文的消融项）· **not implemented in this repository** (an ablation in the paper) |
| 附录 B 成对偏置条件（图 7 左）· Appendix B pair-bias conditioning (Fig. 7, left) | **仓库内无实现**（论文的消融项）· **not implemented in this repository** (an ablation in the paper) |
| §3.1 置信模块 | `confidence/head.py::ConfidenceHead` |
| §4.2 / §4.3 论文报告结果用的排序规则 · ranking rules the paper used for its reported results | **无实现**；代码给的是 AlphaFold3 完整的 `confidence/metrics.py::compute_ranking_score`，分项足够自行组合 · **not implemented**; the code provides AlphaFold3's full `compute_ranking_score`, and its terms suffice to combine them yourself |
| 表 3 模型阶梯 S/M/L/XL | `configs/sf2_155m / sf2_410m / sf2_850m / sf2_3b.yaml` |
| 附录 E 原子主干滑窗 128 | `configs/*.yaml` 的 `mask_n_queries: 32`, `mask_n_keys: 128` |
| §4.6 只用 PDB 训练的模型 | `configs/sf2_3b_pdbonly.yaml` |

模型阶梯与论文表 3 逐项核对一致：

| | S (155M) | M (411M) | L (856M) | XL (3.3B) |
|---|---|---|---|---|
| token 维 / 头数 · token dim / heads | 768 / 12 | 1024 / 16 | 1280 / 20 | 2048 / 32 |
| 原子维 / 头数 · atom dim / heads | 256 / 4 | 384 / 6 | 512 / 8 | 768 / 12 |
| 编码主干 / 流主干 块数 · encoding / flow blocks | 8 / 8 | 12 / 12 | 16 / 16 | 20 / 28 |
| 原子编码器 / 解码器 块数 · atom enc / dec blocks | 2 / 2 | 2 / 3 | 2 / 4 | 2 / 6 |

（四列都已对着 `configs/sf2_155m.yaml`、`sf2_410m.yaml`、`sf2_850m.yaml`、`sf2_3b.yaml` 逐项查过；`build_architecture` 实例化 155M 后 `sum(p.numel())` 为 **155.4 M**，与论文的 155M 相符。）

**EN** · The ladder matches Table 3 entry by entry; all four columns were checked against the bundled configs, and instantiating the 155M architecture gives **155.4 M** parameters, as the paper states.

---

## 7. 性能与热点实测 · Where the time actually goes

本节的数字来自一台 **Apple M2 MacBook Air（8 核，16 GB，macOS 27.3，PyTorch 2.8，fp32，仅 CPU）**。测量时这台机器还在同时跑别的任务（`uptime` 记下的 1 分钟负载均值 4–19，5 分钟和 15 分钟均值最高约 85），所以除了 7.1 的数据管线（热态取同一进程里的第三遍，冷启动与 cProfile 各只跑一次，都不是最好值）和 7.2 里标明单轮的 410M、850M，每个数字都是多次重复里的最好值，同一函数在不同轮次里能差 2–4 倍：**同一进程里交替计时的新旧对比（比值）比绝对值可靠，绝对值只当上界看**。这不是和论文 H100 数字的比较，只回答一个问题：除了 Transformer，还有没有值得改写的 CPU 热点。去噪器用随机初始化的权重计时（权重的数值不影响前向耗时）。脚本：[`bench/profile_pipeline.py`](../bench/profile_pipeline.py)（真实数据管线）、[`bench/profile_cpu_paths.py`](../bench/profile_cpu_paths.py)（去噪器与 Python 级热点）、[`bench/bench_chain_pair_iptm.py`](../bench/bench_chain_pair_iptm.py)（新旧实现的对比）。

**EN** · The numbers below were measured on an **Apple M2 MacBook Air (8 cores, 16 GB, macOS 27.3, PyTorch 2.8, fp32, CPU only)**. The machine was running other jobs at the same time (`uptime` recorded one-minute load averages of 4–19 and five- and fifteen-minute averages up to about 85), so every figure except the data-pipeline timings and profile of 7.1 (warm: the third pass in one process; cold start and cProfile: a single run each; none is a best-of) and the single-run 410M and 850M rows of 7.2 is the best of several repeats, and one function can differ 2–4× between rounds: **a ratio from old and new timed alternately in one process is more trustworthy than an absolute time, and absolute times are upper bounds**. This is not a comparison with the paper's H100 figures; it answers one question: besides the transformer, is there a CPU hot path worth rewriting? The denoiser is timed with randomly initialised weights (their values do not change the runtime). Scripts: [`bench/profile_pipeline.py`](../bench/profile_pipeline.py) (the real data pipeline), [`bench/profile_cpu_paths.py`](../bench/profile_cpu_paths.py) (denoiser and Python-level hot paths) and [`bench/bench_chain_pair_iptm.py`](../bench/bench_chain_pair_iptm.py) (old against new).

### 7.1 真实的数据管线 · The real data pipeline

九个示例查询，从解析、搭结构到特征化的整条 CPU 管线，热态（同一进程里的第三遍）：

| 查询 · query | token | 原子 · atoms | 搭结构 · build | 特征化 · featurize | 合计 · total |
|---|---|---|---|---|---|
| `d13_fv_lysozyme`（抗体–抗原） | 352 | 2,728 | 0.36 s | 0.74 s | 1.11 s |
| `cdk2_smiles_ligand` | 311 | 2,410 | 0.34 s | 0.73 s | 1.07 s |
| `cdk2_atp_mg`（kinase 示例） | 330 | 2,429 | 0.29 s | 0.67 s | 0.96 s |
| `typed`（FASTA） | 239 | 2,253 | 0.25 s | 0.67 s | 0.92 s |
| `lambda_repressor_operator` | 224 | 2,238 | 0.22 s | 0.58 s | 0.80 s |
| `cd2_glycan` | 140 | 904 | 0.12 s | 0.25 s | 0.37 s |
| `ubiquitin` | 76 | 601 | 0.08 s | 0.20 s | 0.28 s |
| `dimer_colon`（FASTA） | 66 | 558 | 0.09 s | 0.19 s | 0.27 s |
| `gcn4_zipper` | 66 | 558 | 0.07 s | 0.17 s | 0.24 s |

九个查询合计：热态 4.5–6.0 s（两轮），**新进程里冷启动 13.8–15.2 s**。差出来的约 9 s 是首次使用的代价（主要是载入 CCD），第一个查询要多付 3–4 s，每个进程只付一次。

**EN** · All nine bundled queries, the whole CPU pipeline from parsing through structure building to featurization, warm (the third pass in one process). Together the nine take 4.5–6.0 s warm (two rounds) and **13.8–15.2 s in a fresh process**; the extra ~9 s is first-use cost (mostly loading the CCD), paid once per process, 3–4 s of it by the first query.

**时间花在哪儿 · where it goes.** 对 kinase 示例做 cProfile（剖析本身会把 0.7–1.0 s 放大到约 1.5 s；下面各项的累计时间互相重叠，不能相加）：

| 项目 · item | 所在 · where | 占剖析时间 · share |
|---|---|---|
| `atom_array_from_rdkit`（这个 330 token 的查询里调用 902 次） | atomworks | 52% |
| `add_af3_chiral_features`（手性特征） | atomworks | 24% |
| `parse_atom_array`（解析结构） | atomworks | 21% |
| `get_af3_reference_molecule_features`（参考构象特征，内部会调用上面的 RDKit 转换） | 本仓库 | 20% |

**EN** · A cProfile of the kinase example (profiling itself inflates 0.7–1.0 s to about 1.5 s, and the cumulative times above overlap, so they do not add up) puts the biggest item, atomworks' `atom_array_from_rdkit` (902 calls for this 330-token query), at 52%, atomworks' chirality features at 24%, its structure parser at 21%, and this repository's own reference-feature transform (which calls into the RDKit conversion) at 20%.

### 7.2 去噪器 · The denoiser

SimpleFold2-155M，330 token / 2,640 原子（token 数与 kinase 示例相同，原子数按脚本默认的每 token 8 个合成；kinase 示例实际是 2,429 个原子），CPU：

| 模型 · model | 参数 · params | 每步 · per step | 一个样本（200 步）· one 200-step sample |
|---|---|---|---|
| 155M | 155.4 M | 0.32–0.50 s（三轮，各取最好） | 63–100 s |
| 410M | 410.6 M | 0.97 s（单轮，负载高） | 约 194 s |
| 850M | 856.4 M | 1.49 s（单轮，负载高） | 约 299 s |

参数多 5.5 倍，每步慢约 3 倍（与 410M、850M 同一轮测得的 155M 是 0.50 s 对 1.49 s；表里的 0.32 s 那一轮则是 4.7 倍）。3B 没有测（fp32 权重约 13 GB，在 16 GB 机器上会换页）。

**EN** · SimpleFold2-155M at 330 tokens and 2,640 atoms (the kinase example's token count, with the script's default of 8 atoms per token; the real example has 2,429 atoms), on CPU: 0.32–0.50 s per step in three rounds (best of each), i.e. 63–100 s for a 200-step sample; 410M and 856M took 0.97 s and 1.49 s per step in single, heavily loaded runs (about 194 s and 299 s a sample). Five and a half times the parameters cost about three times the time per step (1.49 s against the 0.50 s of the 155M round measured in the same session; against the 0.32 s round it would be 4.7 times). The 3B model was not run: 13 GB of fp32 weights would swap on a 16 GB machine.

### 7.3 Python 级热点 · The Python-level hot paths

范围（形状真实的合成输入，最好值）。前三行各取三轮 `profile_cpu_paths.py` 的结果；链对 ipTM 的「改动前」一行是 7.5 里两轮交替计时的范围，「现在的实现」一行是这两轮再加第三轮 `profile_cpu_paths.py`（只测新代码，不是交替计时），所以它的上界比 7.5 里的高（2000 token：0.75 s 对 0.58 s）：

| 函数 · function | 330 token | 1000 token | 2000 token |
|---|---|---|---|
| `GraphLaplacian`（键图特征分解；1／4／8 个配体 entity） | 0.9–4.2 ms | 5–16 ms | 23–71 ms |
| `build_ref_conformer_frames` | 1.9–4.5 ms | 7.6–14.8 ms | 19–37 ms |
| `compute_has_clash` | 0.7–2.3 ms | 14–37 ms | 0.13–0.42 s |
| `compute_chain_pair_iptm_matrix`，**现在的实现**（2／8／28 链） | 2–6 ms | 35–93 ms | 0.21–0.75 s |
| 同一函数，**改动前**（交替计时，同一进程） | 4.6–6.2 ms | 0.12–0.23 s | 1.3–2.7 s |

（`GraphLaplacian` 在 4000 token、16 个 entity 时是 0.11–0.23 s。）

**EN** · Ranges, on synthetic inputs of realistic shape, best values. The first three rows span three rounds of `profile_cpu_paths.py`. `GraphLaplacian` at 4,000 tokens and 16 entities takes 0.11–0.23 s. The last two rows are the chain-pair ipTM matrix: 'before' is the range of the two alternating rounds of 7.5 (old and new timed alternately in one process), and 'now' adds a third round from `profile_cpu_paths.py` (new code only, not alternating), which is why its upper ends are higher than in 7.5 (0.75 s against 0.58 s at 2,000 tokens).

### 7.4 结论：不加 Rust · Verdict: no Rust

按 Amdahl 定律，把一条路径重写得再快，也只能省掉它自己占的那一份：

- **在这台 CPU 上**，一个 155M 的样本要 63–100 s，而 kinase 示例的数据准备热态只要 0.7–1.0 s，约占 **1%**；默认 5 个样本时约 **0.2%**。冷启动的 3–4 s 每个进程只付一次。
- **在 GPU 上**，论文附录 I 给的 H100 数字是每个 seed 4.34 s（3B 模型；一个 seed 是一次主干加 5 个扩散样本，100 步采样，其中扩散 3.06 s），并且明确**不含**数据准备。同样的 0.7–1.0 s 一次性准备占「准备加一个 seed」总时间的 **14–19%**（是 4.34 s 本身的 16–23%），跑 5 个 seed（25 个样本）时占 **3–4%**。注意单位：本仓库默认的 5 个样本（`--num-samples 5`）是 5 个 seed、每个一个结构，样本数只相当于论文的一个 seed，所以默认运行大致应对照这个 14–19%（默认 200 步采样时扩散部分翻倍，约 9–12%）。这是推算，不是实测：服务器 CPU 的速度和这台 M2 不同，4.34 s 又是五个测试集里各 36 个按大小分层的靶标的平均，不是 330 token 的数。
- **这 0.7–1.0 s 里一半以上不在本仓库**：最大的单项在 atomworks 的 RDKit 转换，其次是 atomworks 的手性特征和结构解析。把本仓库自己的代码换成无限快的 Rust，最多省掉属于 `simplefold2/data/` 的那一小块。

所以本 fork **不引入 Rust 加速**：工具链、双平台 CI 和一份数值一致性契约的成本，换不来可观测的收益。如果以后数据准备真成了瓶颈，第一步该看的是那 902 次 RDKit 转换能不能按残基类型缓存（没有试过，也没有验证结果是否等价），而那仍是 Python 层的改动：kinase 示例的这 902 次调用里，619 次出自本仓库的 `simplefold2/data/transforms.py`（参考构象特征 300 次，手性 R/S 标签的后备路径 319 次），283 次出自 atomworks 的手性特征，所以约七成的调用（619/902）不必动 atomworks。

**EN** · By Amdahl's law, making a path infinitely fast saves only the share it occupies. **On this CPU** a 155M sample takes 63–100 s against 0.7–1.0 s of warm data preparation for the kinase example, about **1%**, and about **0.2%** with the default five samples; the 3–4 s cold start is paid once per process. **On a GPU**, the paper's Appendix I gives 4.34 s per seed on an H100 (the 3B model; one trunk pass plus five diffusion samples at 100 steps, 3.06 s of it diffusion) and explicitly excludes data preparation, so the same 0.7–1.0 s is **14–19%** of the time for preparation plus one seed (16–23% of the 4.34 s itself) and **3–4%** with five seeds, i.e. 25 samples. Mind the unit: this repository's default of five samples (`--num-samples 5`) is five seeds with one structure each, as many structures as one paper seed, so a default run roughly compares with the 14–19% (about 9–12% at the default 200 steps). That is an inference, not a measurement, because a server CPU is not an M2 and the 4.34 s is an average over 36 size-stratified targets in each of five test sets, not a 330-token figure. And **more than half of that 0.7–1.0 s is outside this repository**: the largest item is atomworks' RDKit conversion, then its chirality features and structure parser, so an infinitely fast Rust port of this repository's own code would save only the small part under `simplefold2/data/`. **This fork therefore adds no Rust**: a toolchain, two-platform CI and a numerics contract cost more than they would return. If data preparation ever becomes the bottleneck, the first thing to look at is whether the 902 RDKit conversions can be cached per residue type (not tried, equivalence not checked) — still a Python change, and not only inside atomworks: of the 902 calls for the kinase example, 619 come from this repository's `simplefold2/data/transforms.py` (300 from the reference-conformer features, 319 from the fallback path of the chirality R/S labels) and 283 from atomworks' chirality features, so about seven in ten of the calls (619 of 902) need no change in atomworks.

### 7.5 唯一的代码改动：链对 ipTM · The one code change

`compute_chain_pair_iptm_matrix` 对每一对链算一个"只含这两条链的复合物"的 ipTM。改动前它对每一对都调用一次 `calculate_iptm`，后者用布尔索引 `pae_prob[..., mask, :, :][..., :, mask, :]` 取子张量：第一次索引把选中的行**整行（长度 $`T`$）**复制出来，第二次再取出 $`(n,n,64)`$ 的块，然后对这个块整个做按 bin 的加权求和，$`n`$ 是这一对的 token 数。对 $`n_{\text{chain}}`$ 条等长的链，所有链对加起来仅整行复制就是 $`(n_{\text{chain}}-1)\,T^2\cdot 64`$ 个数，约为 `pae_prob` 本身大小的 $`n_{\text{chain}}-1`$ 倍。

现在的 `_chain_pair_iptm` 对每个链间块各做一次高级索引，取出**两个链间块**（这一对的两条链各有 $`n_i`$、$`n_j`$ 个 token，$`n=n_i+n_j`$，两块共 $`2\,n_i n_j\cdot 64`$ 个数），只对它们做加权求和，再放进 $`(n,n)`$ 的零矩阵，让最后的带掩码求和和以前在同样形状上进行。其余部分（掩码、归一、取最大）没动。

| token / 链 · tokens / chains | 链对 · pairs | 改动前 · before | 现在 · now | 加速 · speed-up |
|---|---|---|---|---|
| 330 / 2 | 1 | 4.6–6.2 ms | 2.2–3.3 ms | 1.9–2.1× |
| 1000 / 8 | 28 | 0.12–0.23 s | 35–93 ms | 2.5–3.5× |
| 2000 / 28 | 378 | 1.3–2.7 s | 0.21–0.58 s | 4.6–6.3× |
| 3000 / 28 | 378 | 3.1–5.6 s | 0.42–1.18 s | 4.8–7.3× |

两轮交替计时（各取 5 次里最好的），同一台负载很高的机器；每一行新旧结果都一致。第一版改写只把整行复制换成了 `index_select`，实测只有 1.3–1.6×（两轮；更早的一轮在 3000 token 上有过一次 2.1×，噪声很大）——整行复制才是主要开销，这一版把它去掉了。按 $`T^2`$ 从 3000 token / 28 链那一行外推，论文自己的 1PMA（28 链，6,216 token）在这台 M2 上，改动前约 13–24 s，现在约 2–5 s（两轮各自外推的范围；**外推，不是实测**：那时 `pae_prob` 本身约 9.9 GB（fp32），在 16 GB 的机器上会换页）。加速比小于复制量的减少倍数，因为 $`(n,n)`$ 的带掩码求和和每对的固定开销还在。

**等价性，说到哪儿算哪儿。** `tests/test_chain_pair_iptm.py` 在 CPU 上逐位比较新旧实现：多种链布局（交错的、大小悬殊的、只有一个 token 的）、没有 frame 的 token、批维度、float16／bfloat16／float64 输入、非默认的 bin 设置和 eps，全部逐位相同。**这是在 CPU 上观察到的，不是 PyTorch 保证的**：在 MPS 上，3 到 5 条短链（每条 7 到 14 个 token）、几种批形状的小测试里，约四分之一到近一半的链对值与旧实现不同（一次测量 159 个里有 70 个，复测 198 个里有 50 到 56 个），差 1 到 3 个 float32 ulp：典型约 $`2\times10^{-9}`$，最大约 $`10^{-8}`$ 量级（复测见过 $`1.5\times10^{-8}`$，所以这不是上界，随数据变）；CUDA 没有试。唯一有意的差别：某条链的链内块里若有 NaN 或 inf，旧实现会返回 NaN（`nan * 0`），新实现根本不读那一块。

**这个矩阵不参与排序分。** `compute_ranking_score` 用的是整个复合物的 ipTM、pTM、disorder 与 clash；链对矩阵只写进置信度输出里的 `chain_pair_iptm` 和 `ligand_iptm`，并且只在 `--confidence` 且至少有两条链带 frame 时才算，每个结构一次。所以这是一处**速度**修复，不影响选哪个样本。

**EN** · `compute_chain_pair_iptm_matrix` scores each pair of chains as a two-chain complex of its own. Before, it called `calculate_iptm` once per pair, which slices with boolean indexing, `pae_prob[..., mask, :, :][..., :, mask, :]`: the first index copies the selected rows **at their full length $`T`$**, the second takes out an $`(n,n,64)`$ block, and the whole block gets the per-bin weighted sum, with $`n`$ the token count of the pair. For $`n_{\text{chain}}`$ equal chains the whole-row copies alone add up to $`(n_{\text{chain}}-1)\,T^2\cdot 64`$ values over all pairs, about $`n_{\text{chain}}-1`$ times the size of `pae_prob`. `_chain_pair_iptm` now reads only the **two inter-chain blocks** with one advanced-index gather per block, two in all (the two chains of the pair have $`n_i`$ and $`n_j`$ tokens, so $`n=n_i+n_j`$ and the two blocks hold $`2\,n_i n_j\cdot 64`$ values), weights only those, and scatters them into an $`(n,n)`$ matrix of zeros, so the final masked reduction runs on the same shape as before; masking, normalisation and the max are untouched. Over two rounds of alternating timings (best of 5 each) on a heavily loaded machine, the new code is 1.9–2.1× faster at 330 tokens, 2.5–3.5× at 1,000, 4.6–6.3× at 2,000 and 4.8–7.3× at 3,000 tokens with 28 chains, with identical results on every row. A first rewrite that only swapped the row copy for `index_select` measured just 1.3–1.6× in two rounds (an earlier, noisier round showed 2.1× at 3,000 tokens), because the whole-row copy is the dominant cost; this version removes it. Extrapolating by $`T^2`$ from the 3,000-token, 28-chain row, the paper's own 1PMA (28 chains, 6,216 tokens) would go from about 13–24 s to about 2–5 s on this machine, the range over the two rounds (**an extrapolation, not a measurement**: `pae_prob` alone would be about 9.9 GB in fp32, which would swap on a 16 GB machine). The speed-up is smaller than the reduction in copied values because the $`(n,n)`$ masked reduction and per-pair overhead remain.

**EN · How equal.** `tests/test_chain_pair_iptm.py` compares old and new bit for bit on CPU: chain layouts (interleaved, lopsided, one-token chains), tokens without a frame, batch dimensions, float16, bfloat16 and float64 inputs, and non-default bin settings and eps — all identical. **That is observed on CPU, not guaranteed by PyTorch**: on MPS, in small tests (3 to 5 chains of 7 to 14 tokens, several batch shapes) a quarter to nearly a half of the pair values differ from the old code (70 of 159 in one measurement, 50 to 56 of 198 in a re-measurement) by one to three float32 ulp: typically about $`2\times10^{-9}`$, at most about $`10^{-8}`$ (up to $`1.5\times10^{-8}`$ was seen, so this is not a bound and varies with the data); CUDA was not tried. The one deliberate difference: if an intra-chain block holds NaN or inf, the old code returned NaN (`nan * 0`) and the new code never reads that block. **The matrix does not enter the ranking score**: `compute_ranking_score` uses the whole-complex ipTM, pTM, disorder and clash, and the pair matrix only feeds the `chain_pair_iptm` and `ligand_iptm` outputs, computed once per scored structure with `--confidence`, and only when at least two chains have a frame. This is a speed fix; it does not change which sample is chosen.

复现 · reproduce:

```bash
python bench/profile_pipeline.py --input examples/*.json examples/*.fasta --no-profile --repeat 3
python bench/profile_cpu_paths.py --device cpu --what all --repeat 5
python bench/bench_chain_pair_iptm.py --repeat 5
python tests/test_chain_pair_iptm.py
```

---

## 8. 精读发现与勘误 · Careful-read findings and errata

### 8.1 论文没写、代码里有的东西 · In the code, not in the paper

1. **长度条件。** 六个发布配置**全部**设了 `use_length_condition: true`：时间嵌入上还加了一项 $`\mathrm{LN}(\mathrm{Linear}(\log T))`$（`LinearProjector`：无偏置 Linear 后接 LayerNorm），$`T`$ 是 token 数（`flow_transformer.py:359-361`）。论文完全没有提。
2. **原子主干的坐标 RoPE。** 原子编码器／解码器按 `(ref_space_uid, x, y, z)` 做轴向 RoPE，用的是参考构象的连续坐标（除以 5 Å 之后）。论文只写了残基级那四个轴。
3. **R/S 手性 one-hot。** 每个 token 4 维 `[no_chiral, R, S, mixed]`，默认只给配体。论文只提了拉普拉斯特征向量。
4. **融合 pLM 时的 RMS 归一化。** 层混合之后、拼接之前，每个 pLM 的结果各做一次 fp32 的 RMSNorm。
5. **自条件估计先去心。** 喂回去之前按原子掩码减掉质心。
6. **拉普拉斯是广义特征问题**，且只有右端的度矩阵加了 $`10^{-2}I`$；论文只说"eigendecompose the bond-graph Laplacian"。

### 8.2 措辞需要校准的地方 · Wording to calibrate

7. **"滑动窗口注意力（窗口 128）"**（附录 E）。代码实现的是**块局部**注意力：32 个查询为一块，整块共享一个 128 键的窗口（`trunks.py::create_local_attn_bias` 与 `layers.py::_local_block_mask`），和 AlphaFold3 的 `n_queries=32 / n_keys=128` 一致。它不是每个查询各自居中的滑窗。
8. **时间步分布写成 $`t\leftarrow 0.98\,\mathcal{LN}(m,s^2)+0.02\,\mathcal U(0,1)`$**（§3.1）。字面读是两个随机变量的加权和，实际是**混合分布**（以 0.98 的概率抽 logit-normal）。这是常见简写，但按字面实现会得到完全不同的分布。
9. **$`\sigma_{\max}=160`$ 的单位。** 附录 B 说"all as ratios to $`\sigma_{\text{data}}=16`$ Å"，所以初始噪声标准差是 $`160\times16=2560`$ Å，不是 160 Å。代码里 `S_MAX = 160.0` 确实是比值，`processor.scale` 把坐标除以 16 之后才进采样器，并且 `SF2Model.set_sampler` 强制 `sampler.sigma_data == processor.scale`。

### 8.3 代码里的遗留与小问题 · Leftovers and small issues

10. **死配置项。** `BioMoleculeFlowTransformer` 的 docstring 自己写明 `num_heads`、`atom_num_heads`、`output_channels`、`self_cond_rollout_steps` 对推理没有影响——真正起作用的是各子模块自己的同名参数。
11. **编码主干收了个被丢弃的参数。** `_encoder_forward` 把 `c=c_emb` 传给 `encoding_trunk`，而 `TransformerBlock.forward` 把它收进 `**kwargs` 后原样传给注意力层，注意力层只读 `attention_mask`／`flex_local`／`pos`。结果是正确的（编码器本来就该与 $`t`$ 无关），但这个参数是纯噪声，容易让读者以为编码器有条件。
12. **`RMSNorm` 的 eps 在根号外。** `x / (rms_x + eps)` 而不是通常的 `x / sqrt(mean(x**2) + eps)`（`layers.py:181-185`）。数值上几乎无差别，但与别处的 RMSNorm 实现不是逐位等价的——做跨实现对拍时要注意。
13. **`GraphLaplacian` 的 entity 跨度假设。** 它自己的 docstring 就写明：一个 entity 的图覆盖"从它第一个成键 token 到最后一个成键 token"的整段，所以同一 entity 的多个拷贝必须在 token 顺序里相邻（把它们写进查询的同一个 chain 条目里就是相邻的）。中间夹进别的 entity 会变成孤立节点，**改变特征向量**。README 的输入格式一节也提醒了这一点。
14. **`calculate_ptm` 与 `calculate_iptm` 的归一化常数**用的是切片后的 token 数 $`n`$，所以按链对调用时（链对矩阵走的是 `calculate_iptm`，现在是 `_chain_pair_iptm`）每对的 $`d_0`$ 不同——这是 AlphaFold3 的本意（每对当成独立的双链体系打分），但也意味着 §7 里那个加权求和无法在所有链对之间直接共用。
15. **`Predictor._plm` 外面那层 fp32 autocast 并不决定语言模型的精度。** `predict.py:259-261` 用 `torch.autocast(device_type="cuda", dtype=torch.float32)` 包住语言模型的调用，但 E1 与 ESMC（整链模式）在自己的前向里又各开了一层 bf16 autocast（`model/plm/e1.py:103`、`model/plm/esmc.py:203-207`），嵌套时最内层生效。所以语言模型前向的实际精度由内层决定：`model/sf2.py:90-91` 说"语言模型在 bf16 autocast 下运行"在 CUDA 上是对的，外面那层 fp32 在前向里被盖住；没有 CUDA 时所有 autocast 都被关掉，语言模型按 fp32 运行。

### 8.4 论文自己标明的局限 · Limitations the paper states itself

16. 置信模块"不是本工作的重点，可能是次优模型"（§3.1 末）；oracle 与 ranked 的差距主要归因于此。
17. 抗体–抗原与蛋白–RNA 落后于 AlphaFold 系，论文归因于成对归纳偏置在稀缺数据上的帮助，并预期合成数据能补上。
18. 图 14 里的 1PMA 用了两个**训练无关**的引导势（链质心约束 + Vina 式链间排斥）把 28 条链（只有两种序列）里序列相同的拷贝分开；1J5E 与 4YBB 没有用。这是论文明说的，但容易在只看图时被忽略——这三张图并非同一套无引导流程的产物。本仓库没有实现这两个引导势（`grep -rniE "guidance|vina|repulsion" simplefold2` 为空）。

**EN · Summary of §8.** Six things are in the code but not in the paper: length conditioning on $`\log T`$ (switched on in all six released configs), axial RoPE over the reference conformer's continuous coordinates in the atom trunks, a 4-d R/S chirality feature (ligand tokens only by default), an RMS normalisation of each pLM's layer mix before fusion, centring of the self-conditioning estimate, and the fact that the Laplacian is a generalised eigenproblem whose right-hand degree matrix has $`10^{-2}I`$ added. Three pieces of wording need calibrating: the atom trunks use block-local attention (32 queries sharing a 128-key window, as in AlphaFold3), not a per-query sliding window; the timestep "sum" is a mixture (read literally it would be a weighted sum of two random variables, a very different distribution); and $`\sigma_{\max}=160`$ is a ratio to $`\sigma_{\text{data}}=16`$ Å, so the initial noise is 2560 Å. Six are leftovers or caveats in the code: dead configuration entries the docstring already flags (`num_heads`, `atom_num_heads`, `output_channels`, `self_cond_rollout_steps`; the sub-modules' own parameters are what count), a conditioning argument the encoding trunk silently discards, an `eps` outside the square root in `RMSNorm` (numerically almost identical, but not bitwise equivalent to other implementations, which matters when checking against them), `GraphLaplacian`'s assumption that copies of an entity are adjacent in token order, the per-pair $`d_0`$ in `calculate_iptm` and `_chain_pair_iptm` (AlphaFold3's intent, since each pair is scored as an independent two-chain system, but it means the weighted sum discussed in §7 cannot be shared across all chain pairs), and an fp32 autocast that `Predictor._plm` wraps around the pLM calls but that does not set their precision (E1 and ESMC open their own bf16 autocast inside, so the `SF2Model` docstring is right on CUDA; without CUDA every autocast is off and the pLMs run in fp32). Three limitations are the paper's own: a confidence module it calls possibly suboptimal (blamed for most of the oracle-versus-ranked gap), the antibody–antigen and protein–RNA gap (attributed to the help pair inductive biases give where data are scarce, with synthetic data expected to close it), and the fact that the 1PMA panel of Fig. 14 used two training-free guidance potentials (a chain-centroid constraint and a Vina-style inter-chain repulsion) to keep the identical copies among its 28 chains (two distinct sequences) apart, which the other two panels did not; this repository implements neither potential.

---

## 引用 · Citation

```bibtex
@article{simplefold2,
  title={SimpleFold2: Efficient Biomolecular Co-folding with Transformers},
  author={Wang, Yuyang and Dilip, Rohit and Susskind, Joshua M. and Bautista, Miguel Angel},
  journal={arXiv preprint arXiv:2612.08478},
  year={2026}
}
```
