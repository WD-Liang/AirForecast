# 基于残差相关选站的北京PM₂.₅短时预测与数据时效性分析

## 代码使用说明

将项目完整解压，在 AirForecast 目录下打开终端。实验使用 Python 3.12、CPU、NumPy、pandas 和 scikit-learn，不需要显卡。数据已随包附带。建议在独立虚拟环境中安装依赖。下列命令适用于 Windows PowerShell。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_all.py --cached
```

快速复核会读取附带的逐时预测，重建指标、分类阈值、分组表和区间。不重训选站曲线和离线试验。要从原始数据完整重跑并生成图像，执行下列命令。重跑会覆盖 results 中的同名结果，需要保留原副本时请先复制目录。

```powershell
.\.venv\Scripts\python.exe run_all.py --plots
```

已激活其他环境时可以直接使用 python run_all.py。完整重跑会训练12站的1,980种三站组合，默认最多4个进程，环境变量 AIR_WORKERS 可设为1至12。无 --plots 时只生成数值文件。绘图默认使用 Windows 微软雅黑。其他系统可将 CJK_FONT 环境变量设为本机中文字体文件的完整路径，再执行 python figures.py。原始数据字段、许可和读取方法详见《数据集说明.md》。

## 脚本与输出索引

|入口|实验|结果文件|
|---|---|---|
|train.py|逐站小时对齐、特征生成、三种时距、延迟对照、回归与分类|missing.csv、counts.csv、36份 pred_*.csv.gz|
|select_sites.py|三站预算，比较同期相关、未来相关与残差相关|selected.csv、sparse.csv.gz|
|enumerate_sites.py|各目标站遍历165种三站组合并保留逐时平均绝对误差|triples.csv、random_errors.csv.gz|
|distribution.py|按目标站排序，汇总30轮随机对照|ranks.csv、draws.csv|
|sparse_alarm.py|以原有三站名单训练回归与分类模型，核对预测一致性|sparse_alarm.csv.gz|
|extremes.py|重算表6及各变化组的配对区间|extremes.csv|
|budget.py|外站数分别取1、2、3、5、8、11，重复拟合两种排名的模型|budget.csv、curve.csv|
|outage.py|根据训练名单确定最高频站，模拟整年离线和第四名替补|outage.csv|
|evaluate.py|回归指标、季节与突升分组、循环块自助法、分类阈值、极端过程|metrics.csv、detail.csv、intervals.csv、alarms.csv、event.csv|
|compare.py|三站策略与各参照模型的逐时配对比较|strategy.csv|
|figures.py|按正文顺序绘制图1至图7|flow.png、sites.png、curve.png、distribution.png、strategy.png、pr.png、event.png|

## 复核关键结果

- 表1按 h 汇总 counts.csv。表2的维数对应 features 函数。表3使用 metrics.csv 中 h=6 的结果。
- 表4筛选 strategy.csv 中 ref=local 的行。gain 是参照模型 MAE 减去候选模型 MAE，正数表示候选模型更好。retained 是 gain 与全网实时降幅的比，wins 是误差更低的目标站数。raw 为同期相关，future 为直接未来相关，partial 为残差相关，random 是30次随机抽样的平均绝对误差，all165 为等概率选择三站的期望绝对误差。所有组合均先算绝对误差，再作平均。
- 表5用 outage.csv 的 n 作权重。分别对 normal、outage、backup 求加权均值，离线增幅挽回比例等于（outage−backup）除以（outage−normal）。
- 表6读取 extremes.csv，按实测净增量分组，diff 为三站MAE减实时全网MAE，lower 和 upper 为配对7天循环块重抽样的95%区间，重抽样2000次。其余诊断来自 detail.csv。season 的0、1、2、3依次为冬春夏秋。gap_bin 按外站中位数减本站当前浓度分组，切点为−30和30。
- 表7对 alarms.csv 中每个 model 取首行，即验证集F1最高的门槛。后续同名行提供阈值敏感性对照。event.csv 中 time 为起报时间，绘图时加6小时。
- 所有训练均按时段分割。树随机种子为42，自助抽样种子为2026，随机选站按排序后的目标站序号加2026设置。数值库差异可能导致微小浮点差异。三站方案是每个预测任务读取3个外站，不代表整个系统只用3个站。


## 全组合与随机对照的核查

对每个目标站，将按字母顺序排列的11个外站取三元组合。用种子2026加目标站从0开始的序号随机打乱165种组合，前30组构成不放回随机对照。每个站每个组合只拟合一次，每轮用相同 draw 序号汇总12个站。draws.csv 中 mae 的样本标准差使用 ddof=1，分位数使用线性插值。每个目标站独立抽取，30轮内同一目标站不会重复抽到同一组合。

图4中的名次以本站165种组合的测试集MAE从低到高排列。训练期确定的组合保持不变，测试名次仅供诊断。各站的MAE减去该站组合中位数后作图，横线为最小值到最大值，色块为第一到第三四分位数，橙点为残差法。可在项目根目录按下列顺序单独核验，无需重新训练。

```powershell
python distribution.py
python extremes.py
python evaluate.py
python compare.py
```

快速复算使用保存的组合误差、逐时预测和离线测试结果。使用 python run_all.py --plots 可从原始数据重建全部训练结果和图表。
