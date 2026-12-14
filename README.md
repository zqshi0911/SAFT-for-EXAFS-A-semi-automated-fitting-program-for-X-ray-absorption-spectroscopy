# XAS AutoFit — 同步辐射 EXAFS 自动拟合程序

基于 **Demeter (Athena / Artemis / IFEFFIT / FEFF6)** 与 **Python (SciPy / Pymatgen / ASE / Matplotlib / OpenPyXL)** 混合架构的同步辐射 XAS / EXAFS 自动拟合平台，提供 **交互式 Web GUI**、**命令行 CLI**、**YAML 批量流水线** 与 **Python API** 四种使用方式。

---

## 核心特性

1. **100% 兼容 Athena / Artemis 结果与工程文件**
   - 直接调用本机 **Demeter (IFEFFIT + FEFF6 + Athena/Artemis)** 执行标准 AUTOBK 背景扣除、多 $k$ 权重（如 $k^1, k^2, k^3$）复数 $R$ 空间拟合与协方差误差评估。
   - 每次拟合均可直接导出可编辑的 **Athena (`.prj`)** 与 **Artemis (`.fpj`)** 工程文件，方便人工微调与审稿复核。
   - **跨机器可移植环境配置**：支持 Web GUI 弹窗、CLI `config` 命令、`settings.json` 与 `DEMETER_BASE` 环境变量四种方式自由指定本机 Demeter 路径，无 Demeter 时 Web 界面仍可正常打开并引导配置。
2. **拟合前 $k$ 空间 / $R$ 空间谱图预览与自动选窗依据（所见即所得）**
   - 在正式选择晶体与运行拟合之前，自动展示实验 **`k^w χ(k)`（支持 `k¹ / k² / k³` 与 XANES 切换）** 与 **`|χ(R)|` / `Re[χ(R)]`** 谱图。
   - 在 $R$ 空间图上以竖直虚线叠加**已选散射路径的近似表观峰位（`R_eff − 0.38 Å`）**，一眼验证路径与实验峰是否匹配。
   - 明确给出 **自动推荐 $k$ / $R$ 窗口的物理原因说明**（含数据截断、高 $k$ 噪声/旁瓣规避、主峰谷底定位、最短/最外层壳层包络、信息量 $N_{\mathrm{idp}}$ 与瑞利分辨率 $\delta R$），支持一键采纳或手动覆盖。
3. **标准物质（Foil / 标样氧化物）标定 $S_0^2$ → 样品拟合闭环**
   - `fit-foil` 支持金属 Foil，也支持以已知配位数的**标准氧化物**（如 Fe₂O₃、CuO、CeO₂ 等）标定 $S_0^2$ 并持久化保存至 `calibrations.json`。
   - `fit-sample` 自动关联对应标定记录，拟合样品的配位数 $CN$、键长 $R$、德拜-瓦勒因子 $\sigma^2$ 与能移 $\Delta E_0$。
4. **透射 / 荧光双通道自动诊断与交互确认**
   - 自动评估原始扫描数据中透射与荧光通道的吸收边跳变高度（edge step）与信噪比（SNR）。
   - 对单原子、低负载或透射信号较差的样品自动推荐**荧光模式**；CLI 启动时会自动交互式询问用户确认通道与拟合窗口（也支持 `-y` 静默采用推荐值），Web GUI 提供可视化双通道诊断建议卡片。
5. **独立「选晶体 → 预览 FEFF 路径」工作流（无需盲猜路径）**
   - 无需预存本地 CIF 文件，支持通过 **Crystallography Open Database (COD)** 直接用普通化学式（如 `Cu3Au`、`Fe2O3`、`TiO2`、`NiO`、`CeO2`，程序自动转为 COD Hill 格式）或空间群在线检索晶体（自动缓存于 `cache/cod/`）。
   - 在拟合之前可独立运行 FEFF6 预览所有散射路径：清晰展示**单/多散射类型 (`SS/MS`)、路径路由、散射原子、晶体学配位数 $N$、真实键长 `R_eff`、近似未校正 FT 峰位 `R'`、FEFF 相对振幅 (%) 以及是否落入当前 $R$ 窗口**，支持从多个晶体累加路径，并提供**拟合前自由度与瑞利分辨率实时预检**。
   - 内置基于 Pymatgen 的表面切面与单原子掺杂建模（Web 界面可视化勾选，或使用 `|surface=110|dope=Ti->Fe`），同时兼容本地 `CIF / POSCAR / XYZ`、24 种内置金属标准晶体及合成配位对（`pair:M-L@R`）。
6. **混合全局-局部优化 + 智能防发散阶梯拟合与防过拟合引擎**
   - 先由 Python + FEFF6 在物理边界内进行差分进化全局预搜索以防相位滑移，再交由 Demeter/IFEFFIT 精确收敛。
   - 内置 **智能防发散阶梯拟合 (`smart_fit`)**：自动检测键长漂移（|ΔR| > 0.28 Å）、σ² 越界/爆炸或配位数异常，自动按阶梯执行「全局共享 σ² (`ss_all`) → 弱壳层两步锚定键长精修 → 固定弱壳层 σ²」恢复收敛，并在结果末尾清晰打印 **「本次拟合采用的约束与智能策略说明」**（包含自动选窗原因）。
   - 内置 **Nyquist-Stern 自由度守卫**、**多 $k$ 权重联立**、**Rayleigh 分辨率校验**、**路径 $CN$ 统计显著性审计**、**BIC** 与 **Hamilton F-检验**。
7. **防污染手动保存机制 & 多格式发表级导出**
   - Web GUI 拟合结果默认处于**临时预览状态**，不会自动写入 `results/` 或覆盖 `calibrations.json`；用户核查参数、曲线与约束说明满意后，点击 **「💾 保存本次拟合结果」** 即可一键导出（CLI 中评级为 `POOR` 的失败拟合亦默认不自动落盘，除非加 `--save-failed`）。
   - 自动识别原始光束线 μ(E)、Athena `.prj` 多分组、χ(k) 与纯幅值 |χ(R)|，一键导出 **300 DPI 四联发表图 (PNG / PDF)**、**格式化 Excel 汇总报告 (`.xlsx`)**、Origin 就绪 **CSV 曲线**、**JSON** 及 **`.prj`/`.fpj`**。

---

## 安装与环境配置

### 1. 安装 Python 依赖（推荐 Python 3.9+）

在项目根目录下执行：

```bash
# 方式 A：直接安装依赖
pip install -r requirements.txt

# 方式 B：以可编辑模式安装（同时注册 `xas-autofit` 命令行入口）
pip install -e .
```

核心 Python 依赖包括：`numpy`、`scipy`、`matplotlib`、`pandas`、`openpyxl`、`pyyaml`、`ase`、`pymatgen`、`certifi`。

### 2. 安装必需的外部依赖：Demeter (Athena / Artemis / FEFF6 / IFEFFIT)

> **重要说明**：本程序的核心 EXAFS 背景扣除（AUTOBK）、理论散射计算（FEFF6）与复数 $R$ 空间非线性最小二乘精修（IFEFFIT）依赖本机安装的 **Demeter** 套件（即常用的 Athena / Artemis 桌面软件包自带的 `DemeterPerl` / `perl` / `feff6` / `ifeffit` 引擎）。

- **Windows 用户**：
  1. 前往 Demeter 官方发布页下载并安装 Windows 版 Demeter（包含 Strawberry Perl、Athena、Artemis、FEFF6 与 IFEFFIT）：
     <https://bruceravel.github.io/demeter/> 或 <https://github.com/bruceravel/demeter/releases>
  2. 默认安装目录通常为 `C:\Strawberry\DemeterPerl`（部分用户会自定义安装至 `D:\DemeterPerl` 等目录；确认该目录下包含 `perl\bin\perl.exe` 与 `c\bin\feff6.exe`）。
- **Linux / macOS / Conda 用户**：
  - 可通过 Conda / 源码安装 Demeter（确保 `perl`、`feff6` 与 `Demeter` Perl 模块可用，并记下包含 `bin/feff6` 的前缀路径，如 `/usr/local`、`/opt/demeter` 或 Conda 环境目录）。

### 3. 配置本机 Demeter 路径（4 种方式任选其一）

程序会自动按 **`显式参数` → `settings.json` → `DEMETER_BASE` 环境变量 → `PATH` 中的 `feff6` → 常见默认目录** 顺序查找 Demeter。如果您的 Demeter 安装在自定义目录，可通过以下**任意一种方式**配置：

1. **方式 1：Web GUI 图形界面配置（推荐）**
   - 启动 Web GUI 后，点击右上角 **`⚙ 环境配置 (Demeter)`** 状态按钮（若未检测到 Demeter，页面顶部也会自动弹出提示横幅）。
   - 在弹窗中填入您的 `DemeterPerl` 目录（例如 `C:\Strawberry\DemeterPerl`），点击 **「检测并保存」** 即可自动校验 `perl`、`feff6`、`IFEFFIT` 与 Demeter 版本并保存到本地 `settings.json`（即时生效，无需重启服务）。
2. **方式 2：CLI 命令配置与环境自检**
   ```bash
   # 检测当前环境是否已正确识别 Demeter
   python -m xas_autofit config --check

   # 指定并保存本机 Demeter 安装目录到 settings.json
   python -m xas_autofit config --demeter-base "C:\Strawberry\DemeterPerl"
   ```
3. **方式 3：手动创建本地 `settings.json`**
   - 复制项目根目录的 `settings.example.json` 为 `settings.json`（该文件已加入 `.gitignore`，不会被提交到 Git），修改其中的路径：
     ```json
     {
       "demeter_base": "C:\\Strawberry\\DemeterPerl"
     }
     ```
4. **方式 4：设置系统环境变量 `DEMETER_BASE`**
   - Windows PowerShell：
     ```powershell
     $env:DEMETER_BASE = "C:\Strawberry\DemeterPerl"
     ```
   - Linux / macOS：
     ```bash
     export DEMETER_BASE="/opt/demeter"
     ```

### 4. 运行环境自检

```bash
python -m xas_autofit config --check
```

---

## 快速上手（三种使用方式）

> 以下命令均在项目根目录下执行（如已通过 `pip install -e .` 安装，也可将 `python -m xas_autofit` 替换为 `xas-autofit`）。

### 方式一：交互式 Web GUI（推荐日常使用）

Windows 用户可直接双击根目录的 `launch_gui.bat`，或在任意终端执行：

```bash
python -m xas_autofit web --port 8765
```

可选参数：`--host 127.0.0.1`、`--port 8765`、`--no-browser`（不自动弹出浏览器）。

**Web 界面四步式工作流：**
1. **Step 1A — 数据加载与通道识别（左侧边栏）**：选择工作区文件或上传数据/CIF，点击「识别」。自动识别元素、吸收边、$E_0$ 及 `.prj` 全部分组；若检测到透射与荧光双通道，自动弹出**双通道诊断与推荐卡片**（单原子/弱透射样品推荐荧光）。
2. **Step 1B — 拟合前 $k$ / $R$ 空间谱图预览与自动选窗依据（右侧顶部工作台）**：
   - 文件识别完成后自动展示两幅并排交互式预览图：左侧为 **$k$ 空间 `k^w χ(k)`**（支持一键切换 `k¹ / k² / k³ / XANES`），右侧为 **$R$ 空间 `|χ(R)|`**（支持切换 `|χ(R)|` / `|χ(R)| + Re` / `Re[χ(R)]`），阴影区实时标出当前或推荐的 $k$ / $R$ 窗口。
   - 下方 **「💡 自动推荐窗口与原因说明」** 面板明确解释为何预设当前 $k_{\min}, k_{\max}, R_{\min}, R_{\max}$，并给出信息量 $N_{\mathrm{idp}}$ 与瑞利分辨率 $\delta R$；点击 **「✓ 采纳推荐 k / R 窗口」** 即可一键填入侧边栏，也可在侧边栏微调并实时查看阴影窗口变化。
   - 随着您在下方勾选散射路径，右侧 $R$ 空间图会自动叠加每条路径的**近似表观峰位虚线（`R_eff − 0.38 Å`）**，并按路径范围动态更新推荐 $R$ 窗口。
3. **Step 2 — 选晶体 & 预览 FEFF 路径（工作台下半部）**：
   - 在 4 个来源标签页中任选晶体：**在线搜索 COD**（输入普通化学式如 `Cu3Au`、`Fe2O3`、`TiO2` 点击搜索并选用）、**内置标准金属**、**本地 CIF/POSCAR** 或 **快速合成配位对 (`pair`)**；如需表面掺杂可勾选展开「切出表面晶面 / 单原子替位掺杂」。
   - 点击 **「⚡ 生成 FEFF 路径预览」**，查看完整 FEFF6 散射路径表，点击 **「+ 加入拟合」** 将合理路径加入清单（支持从多个晶体累加路径）。
4. **Step 3 — 核查路径合理性 & 自动拟合**：
   - 在「已选拟合路径清单」中设置各路径 `CN` 初值/固定值与 $\sigma^2$ 约束策略，下方 **实时合理性预检栏** 自动计算 $N_{\mathrm{varys}} / N_{\mathrm{idp}}$ 预算与瑞利分辨率冲突提醒。
   - 点击 **「▶ 确认路径合理，开始自动拟合」**，自动切至结果页查看交互式曲线、300 DPI 四联图、物理诊断与 **「本次拟合采用的约束与智能策略说明」**；默认仅临时预览不污染目录，确认满意后再点击顶部 **「💾 保存本次拟合结果」** 导出报告、工程文件与 $S_0^2$ 标定。

---

### 方式二：命令行 CLI（支持单步交互与批量流水线）

#### 0. 查看与配置 Demeter 环境（`config`）

```bash
# 检查 Demeter / perl / feff6 / IFEFFIT 状态
python -m xas_autofit config --check

# 保存本机 Demeter 安装路径到 settings.json
python -m xas_autofit config --demeter-base "C:\Strawberry\DemeterPerl"
```

#### 1. 查看数据信息、信号质量与 `.prj` 分组（`inspect`）

```bash
# 查看原始扫描文件（自动判断元素、吸收边、E0、透射/荧光信噪比）
python -m xas_autofit inspect path/to/Cu_foil.dat
python -m xas_autofit inspect path/to/sample.dat

# 查看 Athena .prj 内的所有分组名称与各分组质量指标
python -m xas_autofit inspect path/to/project.prj
```

#### 2. 拟合前预览 $k$ / $R$ 空间谱图与自动选窗依据（`preview`）

在正式拟合前，直接提取实验 $k$ / $R$ 空间谱图、查看主峰位置与自动推荐窗口的详细中文物理原因，并可选导出预览图：

```bash
# 打印实验谱图特征峰、推荐 k/R 窗口及完整选窗原因（N_idp / δR）
python -m xas_autofit preview path/to/sample.dat

# 指定荧光通道、k 权重、目标壳层键长（如 M-O @ 1.95 Å 与 M-M @ 2.55 Å），并导出 k+R 预览图
python -m xas_autofit preview path/to/sample.dat \
  --column-mode fluorescence \
  --kweight 2 \
  --target-reffs 1.95,2.55 \
  --plot-out preview_kr.png

# 也兼容 Athena .prj 分组与纯幅值 |chi(R)| 文件
python -m xas_autofit preview path/to/project.prj --prj-group "Sample_1" --plot-out preview.png
```

#### 3. 独立选晶体并预览 FEFF 路径（`search-cod` + `paths`）

```bash
# ① 在线检索 COD 候选晶体（支持普通化学式如 Cu3Au、Fe2O3、TiO2、CeO2）
python -m xas_autofit search-cod Cu3Au
python -m xas_autofit search-cod TiO2 --sg P42/mnm --limit 8

# ② 对选定晶体独立运行 FEFF6，打印完整散射路径预览表（可对照 R 窗口与单散射过滤）
python -m xas_autofit paths "cod_search:Cu3Au" --absorber Cu --edge K --ss-only --rmin-win 1.2 --rmax-win 3.2

# ③ 用 --pick 指定看中的路径编号，直接生成可复用的 CLI --path 参数与 YAML paths: 配置块
python -m xas_autofit paths "cod_search:Cu3Au" --absorber Cu --edge K --ss-only --pick 1,2

# ④ 预览表面切面 + 单原子掺杂体系的 FEFF 路径
python -m xas_autofit paths "cod_search:TiO2;sg=P42/mnm|surface=110|dope=Ti->Fe" --absorber Fe --edge K --ss-only --rmax 4.0
```

#### 4. 标定标准物质 $S_0^2$（`fit-foil`）

```bash
# ① 最简用法：自动识别元素、吸收边与拟合窗口，标定 Cu Foil 并保存为 Cu_K
python -m xas_autofit fit-foil path/to/Cu_foil.dat

# ② 使用在线 COD 晶体标定 Fe Foil（静默模式 -y 跳过交互提示）
python -m xas_autofit fit-foil path/to/Fe_foil.dat \
  --column-mode transmission \
  --structure "cod_search:Fe;sg=I m -3 m" \
  --calibration-name Fe_K_foil -y

# ③ 从 Athena .prj 中指定分组进行标定
python -m xas_autofit fit-foil path/to/project.prj \
  --prj-group "Foil_Ref" \
  --element Cu --edge K \
  --structure Cu_fcc \
  --calibration-name Cu_K_foil

# ④ 无金属 Foil 时，使用标准氧化物（如 CeO2、Fe2O3）固定配位数标定 S0^2
python -m xas_autofit fit-foil path/to/CeO2_std.dat \
  --element Ce --edge L3 \
  --path "Ce-O:cod_search:CeO2;sg=Fm-3m:1:cn=8" \
  --kmin 3.0 --kmax 11.0 --rmin 1.20 --rmax 2.60 --kweights 1,2 \
  --calibration-name Ce_L3_CeO2
```

> **交互式通道与窗口确认说明**：
> - 当 `fit-foil` / `fit-sample` 在交互式终端运行且未加 `-y` 时：
>   1. 若检测到透射/荧光双通道且未指定 `--column-mode`，会自动对比步长与 SNR 并提示确认通道；
>   2. 若 `--kmin/--kmax/--rmin/--rmax` 有任意一项留空（Auto），会自动先运行 `preview`，打印推荐 $k$ / $R$ 窗口与完整物理原因（`k_reason` / `r_reason`），供您按回车采纳或直接输入 `kmin,kmax,rmin,rmax` 覆盖后再开始拟合。
> - 自动化脚本中可加 `-y` / `--yes` 跳过交互询问（程序仍会在拟合前打印推荐窗口与原因）。

#### 5. 拟合待测样品（`fit-sample`）

```bash
# 单壳层 / 同结构样品（自动调用已保存的 Cu_K 标定值）
python -m xas_autofit fit-sample path/to/sample.dat \
  --calibration-name Cu_K \
  --structure Cu_fcc

# 使用 `paths --pick` 生成的精确路径（支持 COD 晶体与共享/固定 sigma^2 约束）
python -m xas_autofit fit-sample path/to/project.prj \
  --prj-group "Sample_Alloy" \
  --calibration-name Cu_K_foil \
  --path "Cu-O:cod_search:CuO:1:share_ss=ss_all" \
  --path "Cu-Cu:cod_search:Cu3Au:1:share_ss=ss_all" \
  --path "Cu-Au:cod_search:Cu3Au:2:share_ss=ss_all" \
  --kmin 3.0 --kmax 12.0 --rmin 1.20 --rmax 3.20

# 多壳层单原子催化剂（使用荧光通道 + 合成配位对 + 内置金属）
python -m xas_autofit fit-sample path/to/Fe_SAC.dat \
  --column-mode fluorescence \
  --calibration-name Fe_K_foil \
  --path "Fe-N:pair:Fe-N@1.95" \
  --path "Fe-Fe:Fe_bcc:1"

# 手动指定固定 S0^2（覆盖标定库）并导出矢量 PDF 图
python -m xas_autofit fit-sample path/to/sample.dat \
  --s02 0.82 --kweights 1,2,3 --pdf
```

#### 6. 一键批量拟合（`batch`）

对于包含多个样品、复杂多壳层约束（共享 $\sigma^2$、固定某路径 $\sigma^2$、表面掺杂模型等）的体系，建议使用 YAML 配置文件执行 `batch` 命令，可自动串联「标样标定 → 样品拟合」并输出合并后的 Excel 汇总表：

```bash
python -m xas_autofit batch configs/example_sample_workflow.yaml --excel-out results/batch_summary.xlsx
```

#### 7. 查询标定库与内置晶体库

```bash
python -m xas_autofit list-calibrations
python -m xas_autofit list-structures
```

#### 8. 常用 CLI 参数速查

| 参数 | 适用命令 | 说明 |
| :--- | :--- | :--- |
| `--demeter-base`, `--check` | `config` | 检测或保存本机 `DemeterPerl` 安装目录至 `settings.json` |
| `--kweight`, `--target-reffs`, `--plot-out` | `preview` | 拟合前预览 FT 的 $k$ 权重、参考路径键长与预览图导出路径 |
| `--name` | `fit-foil`, `fit-sample` | 拟合任务名称（决定输出子目录与文件名） |
| `--element`, `--edge` | `fit-foil`, `fit-sample` | 吸收元素与吸收边（`K`/`L3`/`L2`/`L1`，省略则自动识别） |
| `--column-mode` | `preview`, `fit-foil`, `fit-sample` | 数据通道：`auto`（默认）、`transmission`、`fluorescence`、`column` |
| `--column` | `preview`, `fit-foil`, `fit-sample` | 指定数据列名或 1-based 列号 |
| `--prj-group` | `preview`, `fit-foil`, `fit-sample` | 指定 Athena `.prj` 文件内的分组名或序号 |
| `--structure` | `fit-foil`, `fit-sample` | 结构来源（COD 语法、内置金属名、本地 CIF/POSCAR/XYZ 路径） |
| `--n-shells` | `fit-foil`, `fit-sample` | 未显式指定 `--path` 时，从结构自动选取前 N 个配位壳层（默认 `1`） |
| `--path` | `fit-foil`, `fit-sample` | 显式添加散射路径（可多次重复），格式 `标签:结构源[:路径序号][:cn=值][:share_ss=组名][:sigma2=值]` |
| `--calibration-name` | `fit-foil`, `fit-sample` | 标定库键名（`fit-foil` 用于保存，`fit-sample` 用于读取） |
| `--s02` | `fit-sample` | 手动指定固定的 $S_0^2$ 值（优先级高于 `--calibration-name`） |
| `--e0`, `--rbkg` | `preview`, `fit-foil`, `fit-sample` | 手动吸收边能量 $E_0$ (eV) 与 AUTOBK 截断半径 `rbkg`（默认 `1.0` Å） |
| `--kmin`, `--kmax` | `preview`, `fit-foil`, `fit-sample` | 傅里叶变换 $k$ 空间窗口 (Å⁻¹) |
| `--rmin`, `--rmax` | `fit-foil`, `fit-sample` | $R$ 空间拟合窗口 (Å) |
| `--kweights` | `fit-foil`, `fit-sample` | 联立拟合的 $k$ 权重，逗号分隔（默认 `1,2,3`；高噪稀相样品推荐 `1,2`） |
| `--rmag-kweight` | `fit-foil`, `fit-sample` | 纯幅值 `|χ(R)|` 文件所对应的 $k$ 权重（默认 `3`） |
| `--out` | `fit-foil`, `fit-sample` | 输出根目录（默认 `results`） |
| `--pdf` | `fit-foil`, `fit-sample` | 额外导出矢量 PDF 图 |
| `--no-demeter-projects` | `fit-foil`, `fit-sample` | 跳过保存 `.prj` 与 `.fpj` 工程文件 |
| `--no-presearch` | `fit-foil`, `fit-sample` | 跳过 Python 全局预搜索，直接由 Demeter 拟合 |
| `--no-smart-fit` | `fit-foil`, `fit-sample` | 关闭智能防发散阶梯拟合 |
| `--save-failed` | `fit-foil`, `fit-sample` | 即使拟合评级为 `POOR` 也强制保存输出文件 |
| `-y`, `--yes` | `fit-foil`, `fit-sample` | 非交互模式，直接采用自动推荐通道与窗口 |
| `--demeter-base`, `--cal-file` | 全局参数（置于子命令前） | 临时指定 Demeter 安装目录 / 自定义 `calibrations.json` 路径 |

---

### 方式三：Python API 调用

在需要自定义分析流程（例如拟合前谱图预览、多模型对比或与其他脚本集成）时，可直接导入核心类：

```python
from xas_autofit.autofit import AutoEXAFSFitter
from xas_autofit.config import FitConfig, PathSpec, check_demeter_environment
from xas_autofit.reporting import export_fit_reports
from xas_autofit.principles import evaluate_and_rank_models

# 1. 检查 Demeter 环境
env = check_demeter_environment()
assert env["ok"], env["message"]

fitter = AutoEXAFSFitter(calibration_file="calibrations.json")

# 2. 拟合前预览 k/R 谱图与自动选窗依据
prev = fitter.preview_spectra("path/to/sample.dat", kweight=2, target_reffs=[1.95, 2.55])
print("推荐 k 窗口:", prev["recommended"]["kmin"], prev["recommended"]["kmax"], prev["recommended"]["k_reason"])
print("推荐 R 窗口:", prev["recommended"]["rmin"], prev["recommended"]["rmax"], prev["recommended"]["r_reason"])

# 3. 执行多壳层自动拟合
cfg = FitConfig(
    data_file="path/to/project.prj",
    mode="sample",
    name="Cu_Alloy_Fit",
    element="Cu",
    edge="K",
    prj_group="Sample_1",
    calibration_name="Cu_K_foil",
    kmin=3.0,
    kmax=12.0,
    rmin=1.20,
    rmax=3.20,
    kweights=[1, 2, 3],
    auto_constrain=True,
    max_dof_ratio=0.75,
    paths=[
        PathSpec(label="Cu-O",  structure_source="cod_search:CuO",   scatterer="O",  approx_r=1.95, share_sigma2_group="ss_all"),
        PathSpec(label="Cu-Cu", structure_source="cod_search:Cu3Au", scatterer="Cu", approx_r=2.65, share_sigma2_group="ss_all"),
        PathSpec(label="Cu-Au", structure_source="cod_search:Cu3Au", scatterer="Au", approx_r=2.65, share_sigma2_group="ss_all"),
    ],
    output_dir="results",
)

result = fitter.run(cfg)
export_fit_reports(result, save_pdf=True)
print(result.overall_grade, result.r_factor)
```

> 若需对多个候选配位模型进行防过拟合打分与两两 Hamilton F-检验，可将候选 `AutoFitResult` 列表传入 `evaluate_and_rank_models(results)`。

---

## 晶体结构与配位路径语法

程序支持以下 5 类结构来源，可在 `--structure`、`--path`、Web GUI 或 YAML 配置中统一使用：

| 类型 | 语法示例 | 说明 |
| :--- | :--- | :--- |
| **COD 精确编号** | `cod:9008463` | 直接从 COD 在线下载指定 ID 的 CIF 并缓存到 `cache/cod/` |
| **COD 化学式检索** | `cod_search:Cu3Au`<br>`cod_search:CeO2;sg=Fm-3m`<br>`cod_search:Fe2O3;sg=R-3c` | 按化学式与可选空间群 (`;sg=...`) 检索 COD。支持**普通化学式**（如 `Cu3Au`、`Fe2O3`、`TiO2`），程序会自动规范化为 COD Hill 格式（如 `Au Cu3`、`Fe2 O3`、`O2 Ti`） |
| **表面切面 + 单原子掺杂** | `cod_search:TiO2;sg=P42/mnm\|surface=110\|dope=Ti->Fe` | 通过 `\|` 管道符组合 Pymatgen 表面建模：<br>- `surface=110` 或 `surface=1,1,0`：切出指定密勒指数表面超胞<br>- `term=0`：选择表面终止面序号（可选）<br>- `dope=Ti->Fe`：将表面 `Ti` 位点替位掺杂为吸收原子 `Fe` |
| **合成配位对** | `pair:Fe-N@1.95`<br>`pair:Cu-O@1.95` | 无需完整晶体，即时生成指定吸收原子-配体键长 $R$ (Å) 的合成团簇供 FEFF6 计算 |
| **内置金属 / 本地文件** | `Ni_fcc`, `Cu_fcc`, `Fe_bcc`, `Au_fcc`<br>`path/to/model.cif` | 内置 24 种常见金属晶体（运行 `list-structures` 查看）；也支持本地 `.cif`、`POSCAR`、`.xyz` |

### YAML 批量配置字段说明

在 YAML 文件中（可参考 `configs/` 目录下的通用示例配置），每个 `jobs` 条目下 `paths` 支持精细控制：

```yaml
paths:
  - label: Fe-O                                                   # 路径显示名
    structure_source: "cod_search:TiO2;sg=P42/mnm|surface=110|dope=Ti->Fe"
    scatterer: O                                                  # 目标散射原子（按原子种类+距离精准匹配 FEFF 路径）
    approx_r: 1.95                                                # 近似键长 (Å)，自动匹配最接近的 FEFF 路径
    cn_init: 6.0                                                  # CN 初始猜测（标样模式下改用 cn_fixed: 6.0）
    # sigma2_fixed: 0.010                                         # 可选：对弱二壳层固定 sigma^2 以打破 CN-sigma^2 强相关
    # share_sigma2_group: ss_all                                  # 可选：多个路径共享同一 sigma^2 变量以节省自由度
    # share_delr_group: alpha*reff                                # 可选：各向同性晶格缩放约束
    # share_e0: true                                              # 默认 true，所有路径共享全局 delta_E0
```

---

## 内置物理原则与防过拟合机制

为避免自动化拟合单纯追求低 $R$-factor 而丧失物理意义，`xas_autofit/principles.py` 将关键 EXAFS 分析原则直接融入引擎：

1. **Nyquist-Stern 自由度守卫（`auto_constrain: true`, `max_dof_ratio: 0.75`）**
   - 根据 $N_{\mathrm{idp}} = \frac{2\,\Delta k\,\Delta R}{\pi} + 1$ 计算信息上限，要求自由变量数 $N_{\mathrm{varys}} \le 0.75\,N_{\mathrm{idp}}$。
   - 若用户设置的自由参数超出预算，引擎按以下物理层级自动施加约束并在报告中记录原因：
     - **Tier 1**：所有路径共享全局能移 $\Delta E_0$；
     - **Tier 2**：按化学族分组共享 $\sigma^2$（轻配体 `O/N/C/S/...` 一组 `ss_ligand`，金属壳层一组 `ss_metal`）；
     - **Tier 3**：仍超限时全局共享单一 `ss_all`；
     - **Tier 4**：必要时启用各向同性键长缩放（`alpha * reff`）。
2. **多 $k$ 权重联立与窗口选择**
   - 常规含轻/重散射原子（如 `O` + `Cu` + `Au`）体系默认采用 `[1, 2, 3]` 联立拟合，有效解耦轻元素（低 $k$ 主导）与重金属（高 $k$ 主导）以及 $CN$ 与 $\sigma^2$ 的相关性。
   - 对高 $k$ 段信噪比下降明显的稀相样品，建议在 Step 1B 预览中观察 $k^2/k^3$ 噪声抬升位置，收缩 $k_{\max}$ 并采用 `kweights: [1, 2]`。
3. **统计模型筛选与物理边界审计**
   - **物理边界红绿灯**：自动检查 $R$-factor（`< 0.02` 为佳，`> 0.05` 判欠拟合）、σ² ∈ `[0.001, 0.025]` Å²、|ΔE₀| ≤ 10–14 eV、|ΔR| ≤ 0.25 Å、CN > 0，给出 `EXCELLENT / GOOD / WARNING / POOR` 评级。
   - **路径统计显著性**：检验 $CN / \sigma_{CN} \ge 1.5$，当误差棒大于等于拟合配位数时提示过拟合风险。
   - **Rayleigh 空间分辨率**：检查相邻壳层键长差是否大于 $\delta R = \frac{\pi}{2\Delta k}$。
   - **Hamilton F-检验与 BIC**：新增壳层必须通过显著性检验（`p < 0.05`）且改善 BIC，而非仅靠自由度堆砌拉低 $R$-factor。

---

## 输出文件说明

每次拟合完成后，默认在 `results/<任务名>/` 目录下生成以下文件：

| 文件 | 说明 |
| :--- | :--- |
| `<任务名>_fit.png` (可选 `.pdf`) | 300 DPI 四联发表图（$k$-空间拟合、$R$-空间幅值与各壳层分解、$R$-空间实部、拟合参数与诊断摘要） |
| `<任务名>_report.xlsx` | 格式化 Excel 拟合参数表与诊断报告（`batch` 模式还会生成多样品汇总 `.xlsx`） |
| `<任务名>_curves.csv` | Origin / Igor 就绪的原始与拟合曲线数据（$k$ 空间、$R$ 空间幅值/实部/虚部及单路径分量） |
| `<任务名>_result.json` | 完整结构化拟合参数、协方差误差棒、窗口信息与诊断记录 |
| `<任务名>.prj` / `<任务名>.fpj` | 原生 Athena 与 Artemis 工程文件，可直接用桌面软件打开二次编辑 |

---

## 目录结构

```text
.
├── launch_gui.bat              # Windows 一键启动本地 Web GUI（可移植路径）
├── requirements.txt            # Python 依赖清单
├── pyproject.toml              # 现代 Python 打包与 `xas-autofit` 入口配置
├── settings.example.json       # 本地 Demeter 路径配置模板（复制为 settings.json 使用）
├── configs/                    # YAML 批量拟合示例配置
├── tests/
│   └── test_pipeline.py        # 端到端自动化单元测试与集成验证
└── xas_autofit/
    ├── config.py               # 跨平台 Demeter 环境定位、用户配置持久化与吸收边表
    ├── parser.py               # 多格式智能解析、元素/吸收边识别与双通道 SNR 对比
    ├── crystal_db.py           # COD 在线晶体数据库检索与本地缓存
    ├── structures.py           # COD / 表面切面掺杂 / CIF / 内置金属 / 合成配位对 feff.inp 生成器
    ├── feff_engine.py          # FEFF6 运行器、feffNNNN.dat 解析与 IFEFFIT 等价 FFT
    ├── demeter_bridge.py       # Python <-> Demeter/IFEFFIT 弹性桥接封装
    ├── scripts/demeter_runner.pl # Demeter Perl 执行后端
    ├── principles.py           # Nyquist-Stern 自由度守卫、Hamilton F-检验与物理合理性审计
    ├── autofit.py              # 拟合前 k/R 预览、自动选窗解释与混合全局-局部自动拟合引擎
    ├── reporting.py            # 300 DPI 四联图、Excel 报告与 CSV/JSON 导出
    ├── cli.py                  # 命令行入口（config / inspect / preview / search-cod / paths / fit / batch / web）
    └── web/                    # 零依赖本地交互式 Web GUI（server.py + index.html）
```
