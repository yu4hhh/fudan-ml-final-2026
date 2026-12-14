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

## q5_vb_spam：第五题，变分贝叶斯垃圾邮件识别（Enron-Spam）

- `vb_models.py`：变分贝叶斯逻辑回归（Jaakkola–Jordan 局部变分下界 + Gamma 精度超先验 + 精确全协方差/对角近似 + Probit 后验预测）与共轭 Dirichlet–Multinomial 贝叶斯朴素贝叶斯
- `run.py`：自动加载/下载 AUEB 官方 Enron1–Enron6 语料（33,716 封邮件），运行 80/20 分层评估、跨邮箱留一验证（LOMO）、预测不确定性与选择性预测分析及 4 组消融实验
- `plots.py`：生成 ELBO 收敛与校准曲线、LOMO 与选择性预测图
- `results/`：`results.json` 及全部图表

运行：

```bash
pip install numpy scipy scikit-learn matplotlib
python q5_vb_spam/run.py
python q5_vb_spam/plots.py
```
