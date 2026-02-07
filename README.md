# GraduationProject
**CT 肾脏肿瘤语义分割毕业设计项目**

本项目为本科毕业设计，研究内容为 **基于深度学习的 CT 肾脏肿瘤语义分割系统设计与实现**。  
项目基于 PyTorch 框架，使用 KiTS19 公共医学影像数据集，构建并训练 U-Net 及其改进模型，实现肾脏与肿瘤区域的自动分割。

## 1. 项目结构

项目当前工作区结构（节选）：

GraduationProject/
- README.md
- requirements.txt
- run.py
- datasets/
	- kits19_2d.py
- models/
	- unet.py
- rawdata/
	- kits19/
		- changelog.md
		- LICENSE
		- README.md
		- requirements.txt
		- data/
			- kits.json
			- LICENSE
			- case_00000/
			- case_00001/
			- case_00002/
			- ...
- scripts/
	- train.py
- utils/
	- loss.py
- outputs/

注：工作区中存在若干自动生成的 `__pycache__/` 目录，此处未逐一列出。

## 2. 数据集说明

本项目使用 **KiTS19（Kidney Tumor Segmentation Challenge 2019）** 数据集。  
该数据集包含 3D CT 影像及其对应的像素级语义分割标注，标签定义如下：

- 0：背景（Background）
- 1：肾脏（Kidney）
- 2：肿瘤（Tumor）

原始数据统一存放于 `rawdata/` 目录下，保持官方结构不变，以保证实验结果的可复现性。

## 3. 环境配置

### 3.1 Python 环境

```bash
conda create -n graduation_project python=3.9
conda activate graduation_project
