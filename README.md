# Learning Notes · 学习笔记

Slides, Jupyter notebooks and experiments from my [Learn collection](https://hkujasonjiang.github.io/learn.html). Each article is available in English and Chinese. The presentations and ready-to-run notebook bundles are in [Releases](https://github.com/HKUJasonJiang/Learning-Notes/releases/tag/v1.0.0).

这里收录了我在组会和课堂上用过的课件、配套练习和实验脚本。点击专题名阅读中英文笔记，也可以直接在线查看 Notebook。课件和各专题的代码压缩包都放在 Releases 中。

| Notes · 笔记 | Exercises · 练习 | PPTX · 课件 | Code · 代码 |
| --- | --- | --- | --- |
| [Generative Models · 生成式模型](https://hkujasonjiang.github.io/learn/GenerativeModels.html) | [6 notebooks](GenerativeModels/notebooks/) | [54 slides](https://github.com/HKUJasonJiang/Learning-Notes/releases/download/v1.0.0/Generative-Models.pptx) | [Download ZIP](https://github.com/HKUJasonJiang/Learning-Notes/releases/download/v1.0.0/Generative-Models-Code.zip) |
| [AI Agents · AI 智能体](https://hkujasonjiang.github.io/learn/AIAgents.html) | [4 notebooks](AIAgents/notebooks/) | [23 slides](https://github.com/HKUJasonJiang/Learning-Notes/releases/download/v1.0.0/AI-Agents.pptx) | [Download ZIP](https://github.com/HKUJasonJiang/Learning-Notes/releases/download/v1.0.0/AI-Agents-Code.zip) |
| [3D Reconstruction · 三维重建](https://hkujasonjiang.github.io/learn/Reconstruction3D.html) | [4 notebooks](Reconstruction3D/notebooks/) | [41 slides](https://github.com/HKUJasonJiang/Learning-Notes/releases/download/v1.0.0/3D-Reconstruction.pptx) | [Download ZIP](https://github.com/HKUJasonJiang/Learning-Notes/releases/download/v1.0.0/3D-Reconstruction-Code.zip) |

## Running the examples · 运行示例

Open a notebook in JupyterLab or VS Code and run its cells in order. The 14 exercises use Python 3 and NumPy. The AI agent exercises use only the Python standard library.

```sh
python -m pip install numpy jupyterlab
python -m jupyterlab
```

- [Generative Models](GenerativeModels/) includes six notebooks and twelve separate experiment scripts. See the topic README for training dependencies, inputs and run order.
- [AI Agents](AIAgents/) includes four offline exercises. No robot, API key or network service is required.
- [3D Reconstruction](Reconstruction3D/) includes four numerical exercises and references to the original research implementations.

用 JupyterLab 或 VS Code 打开练习，按顺序执行单元格。生成模型的训练脚本和练习彼此独立，运行训练脚本前请查看专题说明。智能体练习使用模拟数据，三维重建练习用小型数值例子说明几何与渲染原理。

## Video tutorials · 视频教程

[Unreal Engine · 建筑数字孪生](https://hkujasonjiang.github.io/learn/UnrealEngine.html) is a video series covering Blueprints, BIM, sensors, Niagara, C++ plugins and earthquake simulation. The article links directly to the Bilibili lessons.

[Jun Jiang · 江俊](https://hkujasonjiang.github.io/)
