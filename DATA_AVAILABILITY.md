# Data Availability / 数据可用性说明

Raw data are not redistributed in this release package.

本次开源发布不包含任何原始数据文件。

The original research workspace used the following local filenames and mapped them to the official upstream sources below.

原始研究工作区中使用的本地文件名及其对应上游官方来源如下表所示。

| Dataset | Local filename used in research / 研究中使用的本地文件名 | Official source / 官方来源 | URL |
|---|---|---|---|
| German Credit (Statlog) | `dataset/german.data` | UCI Machine Learning Repository | <https://archive.ics.uci.edu/ml/datasets/statlog+(german+credit+data)> |
| South German Credit | `dataset/SouthGermanCredit.asc` | UCI Dataset: South German Credit Update | <https://archive.ics.uci.edu/dataset/573/south+german+credit+update> |
| Give Me Some Credit | `dataset/give_me_some_credit_cleaned.csv` | Kaggle Competition | <https://www.kaggle.com/c/GiveMeSomeCredit> |
| Shandong Public Fund | `dataset/shandong.csv` | Shandong Open Data Platform | <http://data.sd.gov.cn/cmpt/cmptDetail.html?id=26> |
| Fannie Mae Single-Family Credit Risk Transfer | `dataset/2008q1.csv` | Fannie Mae Capital Markets | <https://capitalmarkets.fanniemae.com/credit-risk-transfer/single-family-credit-risk-transfer/> |
| Bank Fears (Indessa) | `dataset/bankfear.csv` | Kaggle Notebook/Dataset Page | <https://www.kaggle.com/code/codenamekash/bank-fears-loanliness> |

This release package contains only SANet source code and dataset-specific parameter files. Users must obtain any underlying datasets from their original sources or authorized internal channels.

本发布包仅包含 SANet 源代码与数据集对应的参数文件。使用者需从原始来源或经授权的内部渠道自行获取底层数据。

Important note: some local CSV files used in experiments are cleaned or field-aligned derivatives generated in the research workflow, rather than untouched upstream release files.

重要说明：部分实验中使用的本地 CSV 文件属于研究流程中的清洗版或字段对齐版，并非上游平台直接发布的未处理原始文件。
