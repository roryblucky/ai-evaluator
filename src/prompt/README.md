# 基于 DSPy 的 Prompt 优化 CLI 工具

该工具提供 prompt 初始化、评估、迭代优化与版本管理的完整工作流，基于 [DSPy](https://dspy.ai/) 框架实现。安装后将获得命令行程序 `prompt`。

## 安装

- 确保 Python `>=3.11.9`
- 在项目根目录执行：

```bash
python -m pip install -e .
```

> 安装会自动拉取依赖 `dspy`；如果使用 OpenAI/Anthropic 等模型，请在环境变量中设置相应的 API Key（如 `OPENAI_API_KEY`）。

## 快速开始

1) 初始化配置

```bash
prompt init --path prompt_config.json --dataset data/train.jsonl --input-key input --output-key output
```

将生成默认配置 `prompt_config.json`，包含模型、数据集与优化策略等信息。

2) 执行优化

```bash
prompt optimize --config prompt_config.json --dataset data/train.jsonl --instruction "You are a helpful assistant" -k 5
```

- `-k` 控制 few-shot 示例数量
- 在未配置可用的 LM 时，指令优化将使用启发式回退逻辑；配置成功则使用 DSPy 的优化能力（如 MIPROv2）。

3) 评估当前程序/指令

```bash
prompt evaluate --config prompt_config.json --dataset data/dev.jsonl
```

输出 `exact_match` 等基础指标。

4) 导出指定版本

```bash
prompt export --config prompt_config.json --version 20250101-123000 --format json --out exports/prompt.json
```

- 支持 `json` 或 `txt` 格式
- 版本文件默认保存在 `prompt_versions/` 目录下

## 数据格式

- 训练/评估数据集使用 JSONL（每行一个样本）：

```json
{"input": "问题A", "output": "答案A"}
{"input": "问题B", "output": "答案B"}
```

- 字段名由 `--input-key` 与 `--output-key` 控制，默认分别为 `input` 与 `output`

## 优化策略

- Few-shot 示例选择：默认按输入长度升序选取前 `k` 个，以降低提示长度；可根据需要扩展更复杂的选择逻辑
- 指令优化：
  - 优先使用 DSPy 的优化器（如 `MIPROv2`）对指令进行迭代改写
  - 无法配置 LM 时回退为启发式增强（保证 CLI 在无外部依赖下也可运行）

## 版本管理

- 每次 `optimize` 会将 `PromptSpec` 快照及评估指标存入 `prompt_versions/`，文件名为时间戳（如 `20250101-123000.json`）
- `export` 可直接导出指定版本的 JSON 或纯文本形式

## 配置文件说明

默认配置文件为 `prompt_config.json`，保存在当前工作目录（可通过 `prompt init --path <file>` 指定）。当运行 `optimize`/`evaluate` 且未提供 `--config` 时，程序会使用默认文件名并在不存在时写入一份默认配置。

配置项：
- `model`：字符串，DSPy 使用的模型标识（LiteLLM 格式），例如 `openai/gpt-4o-mini`
- `api_key_env`：字符串，读取 API Key 的环境变量名，例如 `OPENAI_API_KEY`
- `dataset_path`：字符串或 `null`，训练/评估数据集 JSONL 路径；可在命令行通过 `--dataset` 覆盖
- `input_key`：字符串，数据输入字段名，默认 `input`
- `output_key`：字符串，数据输出字段名，默认 `output`
- `strategies`：字符串数组，启用的优化策略，支持 `few_shot`、`instruction_opt`
- `output_dir`：字符串，版本快照输出目录，默认 `prompt_versions`

示例：

```json
{
  "model": "openai/gpt-4o-mini",
  "api_key_env": "OPENAI_API_KEY",
  "dataset_path": "data/train.jsonl",
  "input_key": "input",
  "output_key": "output",
  "strategies": ["few_shot", "instruction_opt"],
  "output_dir": "prompt_versions"
}
```

字段用途速览：
- `model`/`api_key_env` 用于配置 DSPy 的 LM（参见 `src/prompt/core/strategies.py:56`、`src/prompt/core/evaluation.py:26`）
- `strategies` 控制优化流程（参见 `src/prompt/cli.py:45`）
- `dataset_path`/`input_key`/`output_key` 用于优化与评估时的数据读取与签名（参见 `src/prompt/cli.py:37`、`src/prompt/core/optimizer.py:19`）

## 设计说明

- 模块化结构：
  - `core/config.py` 配置读写
  - `core/strategies.py` 优化策略（few-shot、指令优化）
  - `core/optimizer.py` 组合策略与版本管理
  - `core/evaluation.py` 评估逻辑
  - `core/versioning.py` 版本快照
  - `utils/logger.py` 统一日志
- CLI 入口：`cli.py`（子命令 `init/optimize/evaluate/export`）
- 单元测试：位于 `src/prompt/tests/`

## 注意事项

- 若需使用 OpenAI/Anthropic 等，需要在环境变量中设置对应的 `*_API_KEY`
- 默认模型为 `openai/gpt-4o-mini`，可在配置文件或命令行中修改
- 本工具遵循 PEP8，包含类型标注与错误处理；关键逻辑处已添加注释

## 许可

隶属本仓库许可政策。