from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from prompt.utils.logger import get_logger
from prompt.core.config import PromptConfig, DEFAULT_CONFIG_FILENAME, default_config
from prompt.core.optimizer import PromptOptimizer, load_dataset
from prompt.core.strategies import FewShotSelectionStrategy, InstructionOptimizationStrategy
from prompt.core.evaluation import Evaluator


logger = get_logger("prompt.cli")


def _load_or_default_config(config_path: Path) -> PromptConfig:
    if config_path.exists():
        return PromptConfig.load(config_path)
    cfg = default_config()
    cfg.save(config_path)
    return cfg


def cmd_init(args: argparse.Namespace) -> None:
    path = Path(args.path or DEFAULT_CONFIG_FILENAME)
    cfg = default_config()
    if args.dataset:
        cfg.dataset_path = args.dataset
    cfg.input_key = args.input_key or cfg.input_key
    cfg.output_key = args.output_key or cfg.output_key
    cfg.save(path)
    print(json.dumps(cfg.to_dict(), ensure_ascii=False, indent=2))


def cmd_optimize(args: argparse.Namespace) -> None:
    config_path = Path(args.config or DEFAULT_CONFIG_FILENAME)
    cfg = _load_or_default_config(config_path)
    if not (args.dataset or cfg.dataset_path):
        raise ValueError("Dataset path must be provided via --dataset or config")
    dataset_path = Path(args.dataset or cfg.dataset_path)  # type: ignore[arg-type]
    data = load_dataset(dataset_path)

    strategies = []
    if "few_shot" in (cfg.strategies or []):
        strategies.append(FewShotSelectionStrategy(k=args.k))
    if "instruction_opt" in (cfg.strategies or []):
        strategies.append(InstructionOptimizationStrategy(cfg.model, cfg.api_key_env))

    optimizer = PromptOptimizer(strategies=strategies, version_dir=Path(cfg.output_dir))
    instruction = args.instruction or "You are a helpful assistant."
    version_id = optimizer.optimize(
        instruction=instruction,
        dataset=data,
        input_key=cfg.input_key,
        output_key=cfg.output_key,
        metadata={"model": cfg.model},
    )
    print(json.dumps({"version": version_id}, ensure_ascii=False))


def cmd_evaluate(args: argparse.Namespace) -> None:
    config_path = Path(args.config or DEFAULT_CONFIG_FILENAME)
    cfg = _load_or_default_config(config_path)
    if not (args.dataset or cfg.dataset_path):
        raise ValueError("Dataset path must be provided")
    dataset_path = Path(args.dataset or cfg.dataset_path)  # type: ignore[arg-type]
    data = load_dataset(dataset_path)

    signature = f"{cfg.input_key} -> {cfg.output_key}"
    evaluator = Evaluator(model=cfg.model, api_key_env=cfg.api_key_env)
    metrics = evaluator.evaluate(
        signature=signature,
        dataset=data,
        input_key=cfg.input_key,
        output_key=cfg.output_key,
    )
    print(json.dumps(metrics, ensure_ascii=False))


def cmd_export(args: argparse.Namespace) -> None:
    config_path = Path(args.config or DEFAULT_CONFIG_FILENAME)
    cfg = _load_or_default_config(config_path)
    optimizer = PromptOptimizer(strategies=[], version_dir=Path(cfg.output_dir))
    content = optimizer.export(version_id=args.version, fmt=args.format)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(content, encoding="utf-8")
        print(str(out_path))
    else:
        print(content)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="prompt",
        description="基于DSPy的prompt优化CLI工具",
    )
    sub = parser.add_subparsers(dest="command")

    p_init = sub.add_parser("init", help="初始化配置文件")
    p_init.add_argument("--path", type=str, help="配置文件路径，默认prompt_config.json")
    p_init.add_argument("--dataset", type=str, help="训练数据集JSONL路径")
    p_init.add_argument("--input-key", type=str, help="数据输入字段名，默认input")
    p_init.add_argument("--output-key", type=str, help="数据输出字段名，默认output")
    p_init.set_defaults(func=cmd_init)

    p_opt = sub.add_parser("optimize", help="执行prompt优化")
    p_opt.add_argument("--config", type=str, help="配置文件路径")
    p_opt.add_argument("--dataset", type=str, help="训练数据集JSONL路径")
    p_opt.add_argument("--instruction", type=str, help="初始指令文本")
    p_opt.add_argument("-k", type=int, default=5, help="few-shot示例数量")
    p_opt.set_defaults(func=cmd_optimize)

    p_eval = sub.add_parser("evaluate", help="评估当前prompt或程序")
    p_eval.add_argument("--config", type=str, help="配置文件路径")
    p_eval.add_argument("--dataset", type=str, help="评估数据集JSONL路径")
    p_eval.set_defaults(func=cmd_evaluate)

    p_exp = sub.add_parser("export", help="导出指定版本的prompt")
    p_exp.add_argument("--config", type=str, help="配置文件路径")
    p_exp.add_argument("--version", type=str, required=True, help="版本ID")
    p_exp.add_argument("--format", type=str, choices=["json", "txt"], default="json")
    p_exp.add_argument("--out", type=str, help="导出文件路径")
    p_exp.set_defaults(func=cmd_export)

    return parser


def main(argv: List[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(args=argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return
    try:
        args.func(args)
    except Exception as e:
        logger.error("Command failed: %s", e)
        raise


if __name__ == "__main__":
    main()