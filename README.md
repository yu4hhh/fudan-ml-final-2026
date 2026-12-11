# 机器学习与神经网络导论（MATH620165）期末编程题代码

## q4_regression：第四题，回归预测

- `data.xlsx`：附件1数据（sheet1 训练，sheet2 测试）
- `run.py`：随机森林、GBDT、MLP、SVR、核岭回归。只在训练集上用 5 折交叉验证调参，测试集只用于最终评估一次；同时运行消融实验
- `plots.py`：生成报告中的图
- `results/`：`results.json`（全部指标与预测值）和图

运行：

```bash
pip install numpy scikit-learn openpyxl matplotlib
python q4_regression/run.py
python q4_regression/plots.py
```
