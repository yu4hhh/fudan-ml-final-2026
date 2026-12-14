# 机器学习与神经网络导论（MATH620165）期末编程题代码

## q4_regression：第四题，回归预测

- `data.xlsx`：附件1数据（sheet1 训练，sheet2 测试）
- `run.py`：随机森林、GBDT、MLP、SVR、核岭回归。只在训练集上用 5 折交叉验证调参，测试集只用于最终评估一次；同时运行消融实验
- `run2.py` / `run3.py`：补充实验（稳健损失 Boosting、高斯过程、特征选择、Ensemble Selection、主成分回归）
- `run_mlp_ablation.py`：同 37 维原始特征下的 MLP 训练稳定性消融（目标标准化 + L-BFGS 及 Bagging 对照）
- `umap_plot.py`：30 项指标的 UMAP 可视化，需要 `umap-learn`
- `plots.py`：生成报告中的图
- `results/`：`results.json`、`results_round2.json`、`results_pca.json`、`results_mlp_ablation.json`（全部指标与预测值）和图

运行：

```bash
pip install numpy scikit-learn openpyxl matplotlib umap-learn
python q4_regression/run.py
python q4_regression/run2.py
python q4_regression/run3.py
python q4_regression/run_mlp_ablation.py
python q4_regression/plots.py
python q4_regression/umap_plot.py
```
