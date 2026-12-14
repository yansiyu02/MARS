# 真实单变量运行与外部资产

## 包含什么、不包含什么

`src/agentic_model_selection` 与 `src/selection_embed` 是完整可导入的主流程与恢复的单变量双通道编码器源码。安装项目不再需要另一个 selection_embedding_experiments 源码仓库。

权重和真实数据不是代码。当前源码包没有将私有数据、9B/8B/0.8B 模型、训练 checkpoint 或独立 ChatTS 源码伪造成已提供。缺失的匹配多变量实现也没有用单变量代码代替。

## 资产布局

编辑 `configs/dual_encoder.json`；所有路径相对这个 JSON 文件解析。

```text
assets/
  data/
    lm_evaluation_data.jsonl           真实查询，独立于训练记忆
    lm_training_data.jsonl             真实训练记忆
  models/
    Qwen3.5-9B/                       完整本地 HF 模型：config/tokenizer/权重
    ChatTS-8B/                        完整本地 HF 模型：config/processor/权重及远端代码
    Qwen3.5-0.8B-Base/                 编码器文本基础模型
  encoders/selection_embedding_ckpt/dual_gate_loss_lambda_0.7/
    checkpoint_best.pt                匹配的真实编码器权重
    config.json                       匹配的配置，不是空模板
  ChatTS/
    chatts/vllm/chatts_vllm.py          使用 vLLM Critic 时必须存在
```

默认模板显式设置 `encoder_text_model`，覆盖配置中可能保留的 HF ID，使运行不依赖联网解析。也可设置 `MARS_TEXT_MODEL_PATH`。配置中相对本地 `text_model` 由编码器配置目录解析；HF ID 在旧入口仍受支持，但统一 CLI 的真实 doctor 要求本地模型资产。

不要用没有关联的随机 checkpoint 填补缺口。doctor 只检查路径、JSONL 和包版本，不反序列化 `.pt`，不能保证权重 shape、训练参数或 tokenizer 的兼容。执行真实模型可能使用 `trust_remote_code`；这是原运行功能，务必只使用可信资产。

## 环境与版本

基础安装：`pip install .`，仅依赖 NumPy。

- `pip install '.[encoder]'`：Torch、Transformers、PEFT、einops、SciPy。
- `pip install '.[train]'`：额外训练依赖（tqdm、accelerate）。
- `pip install '.[encoder,vllm]'`：交给 pip 按包元数据求解 vLLM 0.17 系列环境；**求解成功不等于 Qwen3.5 已受支持**。

根 extras 是安装范围，不是经过本机 GPU 验证的 lockfile。Qwen3.5 需要支持该架构的 Transformers/vLLM；若本地模型 config 的 `model_type` 含 `qwen3_5` 而安装 Transformers <5，doctor 会拒绝。通过这条检查仍不代表一定兼容，具体组合需按目标 GPU 驱动与 vLLM/Transformers 官方兼容矩阵确认。

建议先由目标 GPU 环境选择官方兼容版本，再安装本项目，运行 `pip check`，记录 `pip freeze`、CUDA/驱动信息，并对少量真实查询做 smoke test。不要在不了解原因时使用 `--no-deps` 或修改系统 CUDA。

## 推荐步骤

1. 将有权限的真实资产复制进 `assets/`，或编辑 JSON 指向自己的绝对路径。
2. 保持 `mode=dual-encoder`，不要设置 `mock_actor=true`。检查模型名、checkpoint/config、dtype、设备和显存预算。
3. `mars-ts doctor --config configs/dual_encoder.json --check-gpu`。报告未准备好时退出 2，不启动模型。
4. `mars-ts evaluate --config configs/dual_encoder.json --dry-run` 查看原入口参数。
5. 先小批次真实运行；模板 `limit=8`，如数据更少请同步调整。
6. 开启 SkillHub 时明确提供离线构建的 `evolving_skillhub_load_path`，只从训练记忆构建。默认模板关闭这部分，不冒充完整历史配置。

输出目录必须为空；成功/失败保存在 `portable_run_manifest.json`。发生异常不会自动重试、改用 mock、忽略不匹配权重或恢复历史任务。

## 可移植路径变量

直接使用旧模块时支持 `MARS_PROJECT_ROOT`、`MARS_DATA_DIR`、`MARS_MODEL_DIR`、`MARS_CHATTS_REPO`、`MARS_ENCODER_DIR` 和 `MARS_TEXT_MODEL_PATH`。统一 CLI 以显式 JSON 路径为准。不要将 `_vllm_worker_site` 加入所有 Python 进程的 PYTHONPATH，它仅用于专用 vLLM worker bootstrap。

## 尚未验证

此发行版验收的是真实源码安装、CPU/mock 循环、配置/数据检查、辅助单元测试和打包。没有进行 GPU 推理、权重适配、重训练、历史逐条复现或多变量实验。因此不能把演示成功理解成这些目标已经完成。
