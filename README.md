# kev-pricing：预测每个候选供应商的 token 用量和花费

给定一个请求（query）和若干候选供应商，模型预测**这个 query 会消耗多少 token**，以及**换成每个候选供应商来服务分别要花多少钱**，并给出预测最便宜的那个候选。

本仓库基于 [jaredpalmer/kev](https://github.com/jaredpalmer/kev)（Apache-2.0，基于提交 `2074cc4`）裁剪而来：只保留运行所需的 `kev/` 包，加了一个 token 预测头（`tokshared`），以及路由定价相关的脚本。

## 目录

```
kev/                         模型代码（在上游基础上加了 tokens / tokratio / tokshared 预测头）
scripts/pricing_predict.py   推理：输入 query，输出每个候选的 token 和花费
scripts/pricing_to_kev.py    把原始数据转换成 Kev 训练格式（推理时也用它来生成模型输入）
scripts/pricing_run.sh       训练 + 验证（需要训练数据，不随仓库提供）
scripts/regress_eval.py      在转换后的 dev/test 上评估
scripts/pricing_baselines.py GBDT 基线
models/pricing-g4-nopref/    训练好的模型（约 65MB，随仓库提供）
examples/queries.jsonl       两条虚构的示例输入
setup.sh                     搭建 Python 环境
```

## 快速开始

### 运行要求

| 项目 | 要求 |
|---|---|
| 系统 | Linux x86_64 |
| GPU | 推荐 NVIDIA GPU（模型只有 0.8B，对显存要求不高），驱动支持 CUDA 12（建议 ≥ 570）。没有 GPU 也能用 CPU 跑，只是慢很多 |
| Python | 不需要自己装，`setup.sh` 会用 uv 装 Python 3.13 |
| uv | 需要先安装：`curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| 磁盘 | 约 10GB：Python 环境 7.3GB + 基础模型 1.7GB + 本模型 65MB |
| 网络 | 安装时访问 PyPI 和 GitHub；第一次推理访问 Hugging Face 下载基础模型 |

```bash
git clone <本仓库地址> kev-pricing && cd kev-pricing

# 1. 环境（生成 .venv）
bash setup.sh                 # 需要代理时先 export http_proxy / https_proxy
                              # 不装可选的 CUDA 加速内核：NO_KERNELS=1 bash setup.sh

# 2. 推理（模型已经在 models/pricing-g4-nopref/ 里，不用另外下载）
.venv/bin/python scripts/pricing_predict.py \
    --run models/pricing-g4-nopref \
    --queries examples/queries.jsonl \
    --out outputs/answers.jsonl          # 不写 --out 就输出到屏幕
# 没有 GPU：加 --device cpu
```

参考耗时：`setup.sh` 约 8 分钟；第一次推理要下载基础模型，约 4 分钟；之后加载模型约 1 分钟，每条 query 在 GPU 上不到 1 秒。

## 模型

| 文件 | 大小 | 说明 |
|---|---|---|
| `adapter_model.safetensors` | 43MB | LoRA 权重。仓库里拆成 15 个 `adapter_model.safetensors.part-*` 存放，`setup.sh` 或第一次运行推理时会自动拼回来并校验 sha256 |
| `head.pt` | 2MB | token 预测头 + 元信息（基础模型名和版本） |
| `pricing_format.json` | <1KB | 训练时候选描述的格式，推理脚本会自动读取，**不要删** |
| `tokenizer.json` 等 | 20MB | tokenizer 和配置 |

模型文件已经包含在仓库里，clone 下来就有，不需要另外下载。

**基础模型**是 `Qwen/Qwen3.5-0.8B-Base`（固定在 revision `dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68`），约 1.7GB。第一次运行会自动从 Hugging Face 下载到 `~/.cache/huggingface`，不需要手动处理。

- 换缓存位置：`export HF_HOME=/your/path`
- 用镜像：`export HF_ENDPOINT=https://hf-mirror.com`
- 已下载过、想完全离线：`export HF_HUB_OFFLINE=1`

## 输入格式

每行一个 query，JSON 格式：

```json
{"query_id": "demo-1",
 "input": {
   "user_text": "用户请求的文本（很长会自动截断，保留开头 2/3 和结尾 1/3，共 7168 token）",
   "client": "codex",
   "model": "gpt-6.1-sol",
   "reasoning_effort": "high",                  // 可为 null
   "max_output_tokens": null,                   // 可为 null
   "context_input_tokens_at_start": 18000,
   "seconds_since_last_activity": 45,           // null = 会话里之前没有请求；0 = 有请求还在跑
   "candidates": [
     {"price_prompt_usd_per_M": 0.2, "price_cache_read_usd_per_M": 0.01,
      "price_cache_write_usd_per_M": 0.25, "price_completion_usd_per_M": 1.0,
      "cache_hit_rate": 0.82,                    // 这个候选最近的缓存命中率，可为 null
      "success_rate": 0.99,                      // 可为 null
      "session_preferred": true}                 // 这个模型不看这个字段，但需要存在
   ]}}
```

字段和训练数据（`train_final.jsonl`）一致。如果有 `label` 字段会被忽略。

## 输出格式

每个 query 输出一行：

```json
{"query_id": "demo-1",
 "input_tokens": 122947,           // 预测的总输入 token（所有候选共享）
 "output_tokens": 779,             // 预测的输出 token（所有候选共享）
 "candidates": [
   {"slot": 1,
    "shares": {"prompt": 0.166, "cache_read": 0.834, "cache_write": 0.0},  // 输入 token 在三类间的比例（每个候选不同）
    "tokens": {"prompt": 20358, "cache_read": 102564, "cache_write": 25, "completion": 779},
    "cost_usd": 0.005883},         // = 各类 token × 该候选的单价
   {"slot": 2, "shares": {"prompt": 0.212, "cache_read": 0.788, ...}, ..., "cost_usd": 0.006962},
   {"slot": 3, "shares": {"prompt": 0.259, "cache_read": 0.74,  ...}, ..., "cost_usd": 0.008078}],
 "cheapest_slot": 1}               // 预测花费最低的候选（并列时取编号小的）
```

这是 `examples/queries.jsonl` 第一条的真实输出：历史命中率最高的候选 1，预测缓存读比例最高，所以最便宜。

## 模型怎么工作的（简述）

- 模型输入：query 的信息，加上每个候选的一段描述（单价、近期缓存命中率、近期成功率）。
- 模型输出：
  1. 这个 query 的**总输入 token** 和**输出 token**：由整个 query 决定，所有候选共用；
  2. 每个候选的**输入 token 构成**：普通输入、缓存读、缓存写各占多少比例。
- 花费不是模型直接预测的，而是用公式算：各类 token × 该候选的单价。所以单价变了，不用重新训练。
- 训练时只有实际被选中的那个候选有真实的 token 数，所以 loss 只算在被选中的候选上。

## 效果和局限（使用前请读）

测试集：678 个 query，实际总花费 $20.50。

- **单条预测的误差比较大**：log 花费的平均绝对误差约 1.19，只有 36% 的预测落在真实值的 2 倍以内。适合用来**比较候选**，不适合当作精确报价。
- **节省的估算：33.5%**。这是在 test 集上按以下方法算出来的：
  - 用实际消耗的 token；
  - 每个候选的缓存量按它自己的历史命中率（`cache_hit_rate`）估算；
  - 假设不会失败；
  - 和「保持原来的选择」用同一个公式比较。
- **这个数字偏乐观**：
  - 历史命中率在会话的偏好渠道上比较准，但在其他候选上，真实缓存平均只有它的 50%～75%；
  - 这个模型训练时不看「偏好渠道」，会把大量流量从偏好渠道换走，而换走后缓存会断；
  - 用更接近真实的缓存估计（knn 预测缓存）重算，有偏好渠道的 query 反而可能**多花钱**。
- **要知道实际能省多少，需要线上小流量实验验证。**

## 重新训练

训练数据不随仓库提供。有 `train_final.jsonl`（带 `label.tokens`）的话：

```bash
source .venv/bin/activate      # 训练脚本里直接调用 python，要先激活环境
python scripts/pricing_to_kev.py --src train_final.jsonl --out data/pricing_tokens_nopref --target tokens --drop_preferred
HEAD=tokshared DATA_DIR=data/pricing_tokens_nopref RUN_PREFIX=pricing-toks-nopref RUN_SUFFIX=-ep4 \
    bash scripts/pricing_run.sh options 0 --epochs 4     # 0 = GPU 编号；结果在 runs/pricing-toks-nopref-options-ep4/
echo '{"drop_preferred": true, "knn": false}' > runs/pricing-toks-nopref-options-ep4/pricing_format.json
```

训练会从 `jaredpalmer/kev-0.8b` 热启动（自动从 Hugging Face 下载），单卡约 40 分钟。

## 许可

Apache-2.0，见 `LICENSE`。上游项目：jaredpalmer/kev。
