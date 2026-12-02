# pricing-g4-nopref

预测 query 的 token 用量和每个候选供应商的花费。用法见仓库根目录的 README。

| 项目 | 值 |
|---|---|
| 基础模型 | Qwen/Qwen3.5-0.8B-Base @ dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68 |
| 热启动 | jaredpalmer/kev-0.8b @ 9a45d25eb2ab761841196625383fa1dff0e56c1e（推理时不需要） |
| 微调 | LoRA r=16，全部线性层；预测头 tokshared（d=256）；4 epoch，lr 1e-4，head lr 1e-3 |
| 训练数据 | 2,027 个 query（按会话划分 80/10/10），候选描述**不含**「偏好渠道」字段 |
| 输入格式 | `pricing_format.json`：`{"drop_preferred": true, "knn": false}` |
| 测试集（678 个 query） | log 花费 MAE 1.189；36% 在 2 倍以内；Spearman 0.441 |
| 节省估算（按历史命中率） | 33.5%，偏乐观，见根目录 README 的「效果和局限」 |

本目录下推理需要的文件：
adapter_model.safetensors（git 里是 adapter_model.safetensors.part-* 分块 + .sha256，自动拼接）、adapter_config.json、head.pt、pricing_format.json、tokenizer.json、tokenizer_config.json、chat_template.jinja、training_config.json
