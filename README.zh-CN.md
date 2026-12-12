# segmentation-audit

[English](README.md)

保存语义分割实验的逐图指标和整个测试集汇总，适合图像融合、超分辨率后的下游分割评估。仅依赖 NumPy 和 Pillow，在 CPU 上运行，不包含模型推理。

## 安装和运行

需要 Python 3.9 或更新版本。目前未发布到 PyPI，请从仓库安装：

```sh
git clone https://github.com/shengmaoque-commits/segmentation-audit.git
cd segmentation-audit
python -m pip install .
python examples/synthetic_demo.py demo-report
```

合成示例的预期结果是 mIoU=0.4、前景 mIoU=0.8、PA=0.8。临时示例掩码自动清理，数值报告保留。

评估自己的九类分割结果：

```sh
segmentation-audit --pred predictions --gt ground_truth --num-classes 9 --out reports/run-001
```

预测和 GT 必须是保存整数类别 ID 的单通道或索引图，支持 PNG、TIFF、BMP。不接受 RGB 可视化图，不自动缩放或裁剪。按相对路径去掉扩展名配对，目录结构和图像集合必须一致。输出目录必须尚不存在，原始输入不会被修改或删除。

## 类别名称

支持 1-bit 二值掩码，按类别 ID 0 和 1 读取，无需转换成 RGB 图。

可以添加 `--class-names classes.json`。文件使用 UTF-8 编码，内容是按类别 ID 从 0 开始排列的 JSON 字符串数组，数量必须与 `--num-classes` 一致，名称非空且不重复。

例如二类数据集的文件内容为：

```json
["背景", "前景"]
```

九类实验应填写实际的九个类别名称，不能直接使用上面的二类示例。名称保存在 `protocol.json` 中。

## 保留哪些结果

| 文件 | 内容 |
| --- | --- |
| `per_image.jsonl` | 每张图的完整混淆矩阵、各类 IoU、mIoU、前景 mIoU、PA、有效像素数 |
| `per_image.csv` | 逐图标量指标和各类 IoU，未定义值为空单元格 |
| `summary.json` | 由全测试集累加混淆矩阵计算的指标 |
| `protocol.json` | 类别、忽略标签、缺失类别口径、配对规则和工具版本 |
| `manifest.json` | 相对文件名和输入 SHA-256，供来源核对 |

SHA 不能替代逐图指标，也不能恢复已删除的掩码。工具本身不会删除任何输入数据。

## 指标口径

混淆矩阵行是 GT、列是预测。整组 mIoU 从总混淆矩阵计算，不平均逐图 mIoU。数值均为小数比例，0.8 表示 80%。

- 默认忽略 GT 中的 255；可重复指定 `--ignore-index`，或使用 `--no-ignore`。仅按 GT 忽略，合法 GT 像素上的越界预测会报错。
- v0.3.1 以前，若 Python 调用方把一次性迭代器传给 `evaluate(..., ignore_indices=...)`，第一张图之后可能计入应忽略的像素，保存的忽略列表也可能为空。请核查这类历史报告。命令行传递的是元组。
- 默认背景 ID 为 0，可用 `--background` 修改。前景 mIoU 只从均值中排除背景类别，背景像素上的前景误报仍计入。
- 类别并集为零时，其 IoU 为 JSON `null`。默认 `--absent exclude` 在计算均值时排除这些类别；`--absent zero` 将其按零计入均值，但该类 IoU 仍为 `null`。
- 全部像素被忽略时，PA 为 `null`；没有可参与均值的类别时，相应均值为 `null`。

## 比较两个实验

```sh
segmentation-audit-compare --baseline reports/baseline --candidate reports/new-model --out comparisons/new-vs-baseline
```

比较仅需已保存的数值报告，不需要预测掩码。工具检查逐图和汇总数值的一致性，并要求协议、图像集合、GT 哈希及每张图各 GT 类别的有效像素数匹配。忽略标签按集合比较，旧报告中标签排列不同或重复不影响比较。

- `comparison.json`：整个测试集指标变化和逐类统计。
- `per_class_delta.csv`：各类在两个实验中的 TP、FP、FN、IoU，以及 IoU 变化。
- `per_image_delta.csv`：逐图 mIoU、前景 mIoU、PA 和各类 IoU 变化。

变化值统一为“候选减基线”，仍为小数比例；任一侧未定义时，变化也未定义，不当成零。两侧都填写类别名称时，名称和顺序必须一致。兼容未填写名称的旧报告；若只有一侧有名称，仅借用其名称展示，并在 `class_names_available` 标注。不能据此证明旧报告的类别语义一致。

这些检查验证报告内部一致性，不能证明图像空间对齐，也不能防止蓄意伪造报告。工具不计算检测 AP 或实例分割指标。

## 开发

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
```

欢迎附带最小复现、明确指标口径和回归测试的贡献，参见 [CONTRIBUTING.md](CONTRIBUTING.md)。

CI 还会使用 scikit-learn 独立核对混淆矩阵、各类及平均 IoU、前景 mIoU 和 PA，覆盖固定随机种子下的 1、2、9 类、缺失类别、忽略像素及不同背景 ID。每个用例的数值和依赖版本保存在 Actions 的 `sklearn-reference-results` 产物中。这是指标实现核验，不代表真实数据集上的模型效果。

本地复现（scikit-learn 仅为核验依赖，正常评估无需安装）：

```sh
python -m pip install scikit-learn==1.6.1
python examples/verify_sklearn.py --out reference-results/sklearn.json
```

首次通过的 [120 个用例数值与来源记录](validation/README.md) 也已保存到仓库，不依赖 Actions 临时产物的有效期。
