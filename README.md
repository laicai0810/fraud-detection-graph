# **基于图计算的团体欺诈识别系统**

本项目利用图计算和社区发现算法（如Leiden）来识别金融风控场景中的潜在欺诈团体。通过深度挖掘用户行为、地址、设备等多维度信息，构建复杂的特征网络，并利用图算法将关联紧密、行为异常的用户群体划分为高风险簇。

## **项目特性**

* **模块化设计**: 代码结构清晰，分为配置、特征工程、聚类算法、工具函数和主管道等模块，易于维护和扩展。  
* **可扩展接口**: 采用统一的聚类算法基类，可以轻松集成新的社区发现或聚类算法。  
* **高性能计算**: 深度集成 cuDF, cuML, cuGraph 等RAPIDS库，利用GPU进行端到端的加速，极大提升了处理大规模数据的效率。  
* **自动化流程**: 提供统一的Pipeline接口，可一键完成数据处理、特征工程、模型训练、预测和评估全流程。  
* **丰富的特征工程**: 包含上百个经过精心设计的衍生特征，涵盖时间、地理空间、行为一致性、地址风险等多个维度。

## **文件结构**

fraud\_detection\_graph/  
│  
├── data/                 \# 数据目录  
├── fraud\_detection/      \# 核心源代码  
│   ├── config/           \# 配置文件  
│   ├── features/         \# 特征工程模块  
│   ├── clustering/       \# 聚类算法模块  
│   ├── utils/            \# 工具函数  
│   ├── pipeline.py       \# 核心工作流  
│   └── main.py           \# 主入口  
├── output/               \# 输出目录 (模型, 报告)  
├── requirements.txt      \# 依赖库  
└── README.md             \# 本文档

## **环境准备**

1. 安装依赖:  
   建议使用 conda 创建虚拟环境，并确保安装了支持GPU的Python库。  
   conda create \-n fraud\_detection python=3.9  
   conda activate fraud\_detection  
   pip install \-r requirements.txt

   *注意: cupy, cudf, cuml 等库的安装请参考NVIDIA RAPIDS官方文档，确保与您的CUDA版本兼容。*  
2. 数据准备:  
   将原始的训练数据和测试数据分别命名为 train\_data.csv 和 test\_data.csv，并放置在 data/raw/ 目录下。  
3. 配置项目:  
   打开 fraud\_detection/config/settings.py 文件，根据您的实际情况修改数据路径、列名、模型参数等配置。

## **如何运行**

项目通过 main.py 文件启动，支持训练和预测两种模式。

### **训练模式**

在终端中运行以下命令来训练一个新的Leiden聚类模型：

python \-m fraud\_detection.main \--mode train \--algorithm leiden \--output-model leiden\_v1.joblib

* \--mode train: 指定运行模式为训练。  
* \--algorithm leiden: 选择使用的聚类算法。  
* \--output-model: 指定训练完成后模型保存的文件名。

### **预测模式**

使用已经训练好的模型对新数据进行预测：

python \-m fraud\_detection.main \--mode predict \--input-model output/models/leiden\_v1.joblib \--input-data data/raw/new\_unseen\_data.csv

* \--mode predict: 指定运行模式为预测。  
* \--input-model: 指定要加载的模型文件路径。  
* \--input-data: 指定需要进行预测的新数据文件路径。

预测结果将自动保存在 output/reports/ 目录下。

## **如何扩展**

### **添加新的特征**

1. 在 fraud\_detection/features/ 目录下创建新的函数或类。  
2. 在 feature\_engineering.py 的 engineer\_and\_transform 方法中调用您的新特征提取逻辑。

### **添加新的聚类算法**

1. 在 fraud\_detection/clustering/ 目录下创建一个新的Python文件，例如 my\_new\_algorithm.py。  
2. 在该文件中，创建一个继承自 BaseClusteringAlgorithm 的新类。  
3. 实现 fit, predict, set\_params, get\_params 等必要方法。  
4. 在 pipeline.py 的 clustering\_algorithms 字典中注册您的新算法。  
5. 现在您就可以通过 \--algorithm 参数使用您的新算法了。