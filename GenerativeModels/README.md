# Generative Models · 生成式模型

The six Jupyter notebooks include their inputs and saved numerical results. Open a notebook and run the cells in order. Only NumPy is needed inside the kernel. The first exercise computes an exact example. Exercises 2–6 use saved values from the experiments behind the slides.

六份练习按课件顺序排列。第一份用硬币例子验证贝叶斯公式和 ELBO，后五份用原始实验记录核算结果。数据已内置，无需先训练或下载模型。练习与训练脚本相互独立，重跑训练不会自动替换笔记中的数值。

| Slides | Exercise | Notebook |
| --- | --- | --- |
| 4–13 | Posterior and ELBO · 近似后验 | [01](notebooks/01_variation.ipynb) |
| 15–22 | β sweep · 重构误差和 KL | [02](notebooks/02_vae.ipynb) |
| 24–32 | Denoising a handwritten 7 · 预测噪声 | [03](notebooks/03_diffusion.ipynb) |
| 33–39 | Particle spread · 粒子扩散 | [04](notebooks/04_score.ipynb) |
| 40–46 | Path length · 流匹配轨迹 | [05](notebooks/05_flow.ipynb) |
| 47–53 | Paired controls · 引导笔画倾角 | [06](notebooks/06_control.ipynb) |

```sh
python -m pip install numpy jupyterlab
python -m jupyterlab notebooks
```

## Original experiments · 原始实验

These selected Python scripts are the original experiment sources, separate from the short notebook exercises. Run each group independently from a fresh working copy. Some scripts write data or checkpoints beside the source files and reuse existing checkpoints. No pretrained weights are included. Training can take considerable time. Results may vary by device and package version.

下列每组脚本按顺序运行。需要训练网络的实验会在脚本所在目录写入权重和数据，部分脚本会自动复用旧权重。代码包不含模型权重或课件排版脚本。根据机器配置安装合适的 PyTorch 版本。训练可能耗时较长，硬件和依赖版本也会影响数值结果。

```sh
python -m pip install -r requirements.txt
cd experiments

# 01. Two routes and the variational bound
python gaussian-vi.py
python elbo-fit.py

# 02. AE, VAE and the beta sweep on scikit-learn digits
python ae-fit.py 17
python vae-fit.py 3
python beta-fit.py
python beta-sweep-fit.py

# 03. DDPM. The three binary arrays are synthetic training digits,
# forward-process samples and a fixed noisy test input.
python dd22u-fit.py
python dd28-data.py

# 04. Stochastic particle paths
python sde31.py

# 05. Flow matching
python fm38.py

# 06. Base flow and stroke controller
python cn48train.py
python c49sample.py
```

The recorded β = 0 baseline is included in exercise 02. To regenerate that extra run, add 0 to the beta list for seed 12 in beta-sweep-fit.py. Particle IDs in exercise 05 refer to the original saved run. The same indices may pick different trajectories after retraining.

练习 02 的 β = 0 为额外基线。要补跑这一组，可在 beta-sweep-fit.py 的种子 12 对应列表中加入 0。练习 05 选取的是原始存档中的两条轨迹，重新训练后，相同编号可能对应其他轨迹。
