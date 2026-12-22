# 在 A100 / A800 上运行 DeepSeek V4.1 Flash

`jjlinnn/vllm` 的 `codex/sm80` 分支独立维护 DeepSeek V4.1 Flash 的 Ampere 推理路径。目标是单机 8 张 SM80 卡、TP8、长输入预填充。四项优化默认关闭，允许逐项对比。

代码基于 [上游快照 7a4825a9](https://github.com/vllm-project/vllm/commit/7a4825a90ceb57eca503a10434b81b805b19c389) 和 [算子提交 4195122a](https://github.com/jjlinnn/vllm/commit/4195122ab566a4933faabde64f9b16f2e29e7f5a)。上游后续在 [#75813](https://github.com/vllm-project/vllm/pull/75813) 移除了这里依赖的部分 Ampere 实现和测试。本分支保留这些依赖，后续按需引入修复。

## 验证范围

| 对象 | 已完成 | 尚需验证 |
| --- | --- | --- |
| 早期原型 | vLLM 0.35.0、8 × A100 80 GB、合成请求对照 | 实际业务和长期负载 |
| 本分支的算子提交 | 4 个 CUDA 编译单元分别为 SM80 和 SM90 编译、链接和注册。七个测试文件中 44 项通过、87 项跳过 | 整包构建、19 个新增 GPU 用例、TP8 端到端、A800 实机 |

[原型对照记录](https://github.com/vllm-project/vllm/pull/76072)中，单客户端、1,032,192 输入和 128 输出 token 的首包中位数从 61.225 秒降到 52.102 秒。另一个短输入长输出场景中，八客户端的聚合输出从 1,645.2 降到 1,558.1 token/s。32K 背景答题从 18/24 变为 17/24。上述结果仅供选择复测场景。启用优化后，候选排序和浮点舍入可能改变生成内容。

## 从源码构建

在 Linux 上用完整 Git 克隆构建。下面按 CUDA 13.2、GCC 13+、可用的 Rust 工具链和 `uv` 准备。参考[本版本的 CUDA 构建说明](../docs/getting_started/installation/gpu.cuda.inc.md)。发布版 wheel 和仅替换 Python 的安装方式缺少本分支新增的 CUDA 算子。

```bash
git clone --branch codex/sm80 https://github.com/jjlinnn/vllm.git vllm-sm80
cd vllm-sm80
git rev-parse HEAD
uv venv --python 3.14
source .venv/bin/activate
unset VLLM_USE_PRECOMPILED VLLM_PRECOMPILED_WHEEL_LOCATION
TORCH_CUDA_ARCH_LIST=8.0 uv pip install -e . --torch-backend=cu132
uv pip install pytest
```

如需单独构建服务镜像，在完整克隆的仓库根目录运行以下命令。镜像标签带有当前提交号。下文的检查与启动脚本保存在源码仓库中，命令按上面的可编辑安装环境编写。

```bash
docker build -f docker/Dockerfile --target vllm-openai \
  --build-arg torch_cuda_arch_list=8.0 \
  -t "vllm-sm80:ds41-$(git rev-parse --short=12 HEAD)" .
```

## 先跑单测

在已激活的环境中从仓库根目录运行。无需模型权重。

```bash
.venv/bin/python sm80/check.py --cpu-only
.venv/bin/python sm80/check.py --collect-only
CUDA_VISIBLE_DEVICES=0 .venv/bin/python sm80/check.py
```

第一条执行 7 个分派测试，第二条只列出 26 项，第三条要求 7 个分派测试和 19 个 GPU 测试全部通过。缺少 GPU 或用例跳过都会使第三条命令失败。若要另用 H100 检查算子，构建时设置 `TORCH_CUDA_ARCH_LIST="8.0 9.0"`。H100 的结果无法覆盖 SM80 的整机推理。

## 启动与回退

准备本地权重和 8 张可见的 SM80 卡。请为 [Engram CPU 卸载](../docs/features/engram.md#cpu-offload) 预留主机内存，FP8 表本身约占 200 GB，加载权重还需要额外空间。

```bash
export MODEL=/path/to/DeepSeek-V4.1-Flash-1214
bash sm80/serve.sh full --print
bash sm80/serve.sh stock
```

第一条脚本命令只打印参数。第二条启动基线服务。默认监听 `127.0.0.1:18005`，服务名为 `ds41`。在另一个终端检查 `curl -fsS http://127.0.0.1:18005/health`。记录基线结果后，先停止该服务、等待显存释放，再执行 `bash sm80/serve.sh full`。回退时按相同步骤换回 `stock`。线上使用前保留已验证的旧镜像，以便整版回退。

| 参数 | 选择的预填充路径 |
| --- | --- |
| `stock` | 保留该分支的默认计算路径，关闭四项新增优化 |
| `mqa` | 四个查询复用展开后的 MXFP4 键 |
| `compact` | 直接读取分页 KV，仅写候选分数，再映射回逻辑索引 |
| `mhc` | 融合 mHC 边界上的混合、合并和归一化 |
| `marlin` | 让短专家尾块使用更小的计算分块 |
| `full` | 四项均开启，各自按[适用条件](../docs/configuration/optimization.md#deepseek-v41-flash-prefill-on-nvidia-a100-and-a800)分派 |

各模式统一使用 4,096 token 调度预算、最多 8 个序列、DSpark 5 和仅解码 CUDA Graph。对照时关闭前缀缓存。1,048,576 是单请求输入和输出合计的上限，不能据此推断 8 条满长请求能同时驻留。

## 复测与维护

在第二个终端激活同一环境，设置同一 `MODEL`。用下面的随机输入做对照，切换服务后同步设置 `MODE=full`。每次运行写入独立目录。

```bash
MODE=stock
OUT=$(mktemp -d "/tmp/ds41-${MODE}.XXXXXXXX")
git rev-parse HEAD > "$OUT/commit.txt"
vllm bench serve --backend openai --base-url http://127.0.0.1:18005 \
  --model ds41 --tokenizer "$MODEL" --dataset-name random --seed 41 \
  --random-input-len 131072 --random-output-len 256 --random-range-ratio 0 \
  --max-concurrency 8 --num-warmups 1 --num-prompts 16 --ignore-eos \
  --save-result --save-detailed --result-dir "$OUT"
echo "$OUT"
```

对比首包 P50/P95、输出吞吐、失败数与抢占，再单独做长文检索、代码题和工具调用检查。随机输入只能测性能。发布前需核对实际运行的模型、提交号、卡型、CUDA 版本和测试范围。

引入上游修复时，先从当前分支新建验证分支，挑选需要的提交。检查 Ampere 依赖、CUDA 注册、测试选择及默认回退路径。完成单卡和八卡验证后再合入维护分支。
