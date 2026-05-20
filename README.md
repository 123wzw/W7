# 分子动力学轨迹分析工具

一个基于 Streamlit 的分子动力学轨迹可视化和分析工具，支持 PDB 结构文件和 DCD 轨迹文件的解析、3D 可视化和均方位移（MSD）计算。特别优化了大文件（>1GB）处理性能。

## 功能特性

### 📊 系统信息
- 显示原子数、残基数、链数等基本信息
- 显示轨迹长度、时间步长、总模拟时间
- 显示模拟盒子尺寸

### 🎬 3D 可视化
- 使用 py3Dmol 实现交互式 3D 分子显示
- 多种显示模式：line、cross、stick、ball+stick、cartoon、sphere、surface
- 多种配色方案：chain、residue、secondary structure、element、resname
- 支持轨迹帧切换和动画播放

### 📈 MSD 分析
- 计算均方位移（MSD）
- 支持按原子选择语句计算
- 支持按元素分组计算
- 支持 FFT 加速计算
- 自动线性拟合计算扩散系数 D
- MSD 曲线可视化
- 数据导出为 CSV
- **大文件异步分块处理**（核心优化）

### 📊 RDF 分析
- 计算径向分布函数 g(r)
- **两种计算模式**:
  - **单对计算**: 选择任意两种原子类型计算 RDF
  - **元素矩阵**: 批量计算所有元素对的 RDF
- **三种原子选择方式**:
  - 按元素（如 O-O, O-H, H-H）
  - 按残基名（如 HOH-HOH, SOL-SOL）
  - 自定义选择语句（支持 MDAnalysis 选择语法）
- 可调节计算参数：距离范围、分箱数量、分块大小
- 自相关和交叉相关 RDF 计算
- RDF 曲线可视化
- 数据导出为 CSV
- 支持大文件异步分块处理

### 🔬 原子信息
- 显示所有原子的详细信息
- 支持数据导出为 CSV

## 大文件处理优化

### 智能文件检测
- **> 100MB**: 自动启用分块处理模式
- **> 500MB**: 启用惰性加载（lazy load），避免启动时内存溢出
- 实时显示文件大小和处理状态

### 异步任务队列
- 使用 `ProcessPoolExecutor` 实现多进程并行计算
- 任务在后台执行，不阻塞前端 UI
- 支持任务取消功能
- 自动清理已完成任务（1小时后）

### 分块计算
- 将长轨迹拆分为多个块进行计算
- 可调节分块大小（50-500帧）
- 块结果自动合并，保证计算精度
- 实时进度条显示

## 安装依赖

```bash
pip install -r requirements.txt
```

## 快速开始

### 1. 生成测试数据（可选）

#### 小文件测试（~10MB DCD）
```bash
python generate_large_test_data.py --mode small
```

#### 中等文件测试（~100MB DCD）
```bash
python generate_large_test_data.py --mode medium
```

#### 大文件测试（~1GB DCD）
```bash
python generate_large_test_data.py --mode large
```

#### 超大文件测试（~5GB DCD）
```bash
python generate_large_test_data.py --mode xlarge
```

### 2. 启动应用

```bash
streamlit run app.py
```

### 3. 使用应用

1. 在侧边栏上传 PDB 结构文件和 DCD 轨迹文件
2. 大文件会自动检测并提示使用优化模式
3. 在不同标签页中查看系统信息、3D 可视化、MSD 分析和原子信息
4. 在 MSD 分析页面设置分块大小等参数
5. 点击"计算 MSD"，可在进度条显示时进行其他操作
6. 可随时取消正在执行的计算任务

## 支持的文件格式

- **PDB**: Protein Data Bank 格式 (.pdb)
- **DCD**: CHARMM/LAMMPS 轨迹格式 (.dcd)

## MSD 计算说明

均方位移（Mean Squared Displacement, MSD）的计算公式为：

$$MSD(\tau) = \langle |\mathbf{r}(t+\tau) - \mathbf{r}(t)|^2 \rangle$$

其中 $\tau$ 是滞后时间，$\mathbf{r}(t)$ 是原子在时间 $t$ 的位置。

根据爱因斯坦关系，扩散系数 $D$ 可以通过 MSD 的斜率计算：

$$D = \frac{1}{6} \lim_{\tau \to \infty} \frac{d}{d\tau} MSD(\tau)$$

## RDF 计算说明

### 径向分布函数定义

径向分布函数（Radial Distribution Function, RDF）g(r) 描述了在距离参考粒子 r 处发现另一个粒子的概率密度与理想气体的比值。

$$g_{\alpha\beta}(r) = \frac{1}{\rho_\beta} \frac{dN_{\alpha\beta}(r)}{dV(r)}$$

其中：
- $\rho_\beta$ 是 β 类粒子的平均数密度
- $dN_{\alpha\beta}(r)$ 是距离 α 类粒子 r 到 r+dr 范围内的 β 类粒子平均数
- $dV(r) = 4\pi r^2 dr$ 是球壳体积

### RDF 物理意义

- **g(r) = 0**: 该距离范围内没有粒子（排斥区）
- **g(r) = 1**: 粒子分布与理想气体相同（均匀分布）
- **g(r) > 1**: 该距离范围内粒子出现概率高于理想气体（配位壳层）

### 计算模式

1. **单对计算**: 选择两种原子类型（如 O 和 H），计算它们之间的 RDF
2. **元素矩阵**: 选择多种元素，自动计算所有元素对的 RDF

### 原子选择方式

1. **按元素**: 直接选择元素类型（如 O, H, C, N）
2. **按残基名**: 选择残基类型（如 HOH, SOL, LIG）
3. **自定义选择**: 使用 MDAnalysis 选择语法进行复杂选择

### 参数说明

- **最小半径 (r_min)**: RDF 计算的起始距离（通常为 0 Å）
- **最大半径 (r_max)**: RDF 计算的最大距离（通常为 10-15 Å）
- **分箱数 (nbins)**: 将 r_min 到 r_max 划分为多少个区间
- **分块大小**: 大文件处理时的轨迹分块大小

## 原子选择语法

MDAnalysis 支持丰富的原子选择语法，常用的有：

- `all` - 所有原子
- `protein` - 蛋白质原子
- `backbone` - 主链原子
- `resname HOH` - 残基名为 HOH 的原子
- `element O` - 氧原子
- `resid 1 to 10` - 残基号 1 到 10
- `name CA` - 名为 CA 的原子

## 性能调优建议

### 分块大小选择
- **小文件 (<100MB)**: 使用默认 100 帧
- **中等文件 (100MB-1GB)**: 建议 100-200 帧
- **大文件 (>1GB)**: 建议 50-100 帧，平衡内存使用和计算效率

### 内存优化
- 超大文件建议启用惰性加载
- 计算完成后及时刷新页面释放内存
- 避免同时运行多个计算任务

### 并行计算
- 应用自动使用 CPU 核心数-1 个工作进程
- 大文件分块后可并行处理
- 可在 `task_worker.py` 中调整 `max_workers` 参数

## 项目结构

```
.
├── app.py                  # Streamlit 主应用
├── md_analysis.py          # MDAnalysis 后端模块（含分块计算）
├── task_worker.py          # 异步任务处理模块
├── generate_test_data.py   # 小测试数据生成脚本
├── generate_large_test_data.py  # 大测试数据生成脚本
├── requirements.txt        # Python 依赖
└── README.md               # 使用说明
```

## 技术栈

- **前端框架**: Streamlit
- **分子可视化**: py3Dmol
- **后端分析**: MDAnalysis
- **异步任务**: concurrent.futures.ProcessPoolExecutor
- **数据可视化**: Plotly
- **数据处理**: NumPy, Pandas

## 架构说明

### 异步任务处理流程

```
用户点击计算按钮
    ↓
提交任务到 AsyncTaskManager
    ↓
任务在独立进程中执行（不阻塞 UI）
    ↓
主循环每秒查询任务状态
    ↓
更新进度条和状态信息
    ↓
任务完成后显示结果
```

### 分块计算流程

```
加载轨迹文件
    ↓
根据分块大小拆分轨迹
    ↓
并行计算每个块的 MSD
    ↓
合并所有块的结果
    ↓
计算平均 MSD
    ↓
返回最终结果
```

## 常见问题

### Q: 大文件上传后页面无响应？
A: 这是正常的文件上传过程，文件大小决定上传时间。上传完成后会自动进入处理流程。

### Q: 计算 MSD 时可以切换标签页吗？
A: 可以！计算在后台执行，您可以自由浏览其他标签页。

### Q: 如何取消正在执行的计算？
A: 点击"取消计算"按钮即可终止任务。

### Q: 计算结果会保存多久？
A: 计算结果会保存在会话中，刷新页面或关闭浏览器后会清除。已完成的任务状态会保留 1 小时。

### Q: 支持其他轨迹格式吗？
A: 当前主要支持 DCD 格式，如需支持其他格式（如 XTC、TRR），可以在 `md_analysis.py` 中扩展。
