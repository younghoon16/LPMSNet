# Copyright (c) OpenMMLab. All rights reserved.
import argparse
import os
import os.path as osp
import tempfile
import time
import warnings
from pathlib import Path
from collections import defaultdict

import torch
import torch.nn as nn
import numpy as np
from mmengine.config import Config, DictAction
from mmengine.logging import MMLogger
from mmengine.model import revert_sync_batchnorm
from mmengine.registry import init_default_scope
from mmengine.runner import Runner
from mmengine.utils import ProgressBar

from mmseg.models import BaseSegmentor
from mmseg.registry import MODELS
from mmseg.structures import SegDataSample

try:
    from mmengine.analysis import get_model_complexity_info
    from mmengine.analysis.print_helper import _format_size
except ImportError:
    raise ImportError('Please upgrade mmengine >= 0.6.0 to use this script.')


# TODO: support fuse_conv_bn, visualization, and format_only
def parse_args():
    parser = argparse.ArgumentParser(
        description='MMSeg test (and eval) a model')
    parser.add_argument('config', help='train config file path')
    parser.add_argument('checkpoint', help='checkpoint file')
    parser.add_argument(
        '--work-dir',
        help=('if specified, the evaluation metric results will be dumped'
              'into the directory as json'))
    parser.add_argument(
        '--out',
        type=str,
        help='The directory to save output prediction for offline evaluation')
    parser.add_argument(
        '--show', action='store_true', help='show prediction results')
    parser.add_argument(
        '--show-dir',
        help='directory where painted images will be saved. '
             'If specified, it will be automatically saved '
             'to the work_dir/timestamp/show_dir')
    parser.add_argument(
        '--wait-time', type=float, default=2, help='the interval of show (s)')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config, the key-value pair '
             'in xxx=yyy format will be merged into config file. If the value to '
             'be overwritten is a list, it should be like key="[a,b]" or key=a,b '
             'It also allows nested list/tuple values, e.g. key="[(a,b),(c,d)]" '
             'Note that the quotation marks are necessary and that no white space '
             'is allowed.')
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='none',
        help='job launcher')
    parser.add_argument(
        '--tta', action='store_true', help='Test time augmentation')
    parser.add_argument(
        '--benchmark',
        action='store_true',
        help='Benchmark model inference speed and compute FLOPs/Params')
    parser.add_argument(
        '--input-shape',
        type=int,
        nargs='+',
        default=None,
        help='Input shape for FLOPs calculation. '
             'If not specified, use the first image shape from test dataset. '
             'Format: [height width] or [size] (e.g., 512 512 or 512)')
    parser.add_argument(
        '--warmup-iter',
        type=int,
        default=50,
        help='Number of warmup iterations for inference benchmark')
    parser.add_argument(
        '--bench-iter',
        type=int,
        default=100,
        help='Number of benchmark iterations for inference benchmark')
    parser.add_argument(
        '--batch-sizes',
        type=int,
        nargs='+',
        default=[1, 2, 4, 8, 16],
        help='Batch sizes for inference speed test')
    parser.add_argument(
        '--device',
        choices=['cpu', 'cuda'],
        default='cuda',
        help='Device for inference benchmark (cpu or cuda)')
    parser.add_argument(
        '--log-interval',
        type=int,
        default=10,
        help='Log interval during inference benchmark')
    parser.add_argument(
        '--profile',
        action='store_true',
        help='Use PyTorch profiler for detailed performance analysis')
    # When using PyTorch version >= 2.0.0, the `torch.distributed.launch`
    # will pass the `--local-rank` parameter to `tools/train.py` instead
    # of `--local_rank`.
    parser.add_argument('--local_rank', '--local-rank', type=int, default=0)
    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)

    return args


def trigger_visualization_hook(cfg, args):
    default_hooks = cfg.default_hooks
    if 'visualization' in default_hooks:
        visualization_hook = default_hooks['visualization']
        # Turn on visualization
        visualization_hook['draw'] = True
        if args.show:
            visualization_hook['show'] = True
            visualization_hook['wait_time'] = args.wait_time
        if args.show_dir:
            visualizer = cfg.visualizer
            visualizer['save_dir'] = args.show_dir
    else:
        raise RuntimeError(
            'VisualizationHook must be included in default_hooks.'
            'refer to usage '
            '"visualization=dict(type=\'VisualizationHook\')"')

    return cfg


def calculate_model_complexity(cfg, model, args, logger):
    """Calculate model FLOPs and parameters."""

    # 获取输入形状
    if args.input_shape is not None:
        if len(args.input_shape) == 1:
            input_shape = (3, args.input_shape[0], args.input_shape[0])
        elif len(args.input_shape) == 2:
            input_shape = (3,) + tuple(args.input_shape)
        else:
            raise ValueError('Invalid input shape, expected 1 or 2 values')
    else:
        # 从测试数据集中获取第一个图像的形状
        try:
            from mmseg.datasets import build_dataset
            test_dataset = build_dataset(cfg.test_dataloader.dataset)
            if len(test_dataset) > 0:
                data_info = test_dataset.get_data_info(0)
                if 'img' in data_info:
                    img_info = data_info['img']
                    if 'shape' in data_info:
                        h, w = data_info['shape'][:2]
                    elif 'height' in img_info and 'width' in img_info:
                        h, w = img_info['height'], img_info['width']
                    elif 'ori_shape' in data_info:
                        h, w = data_info['ori_shape'][:2]
                    else:
                        h, w = 512, 512  # 默认值
                    input_shape = (3, h, w)
                    logger.info(f'Using input shape from dataset: {input_shape}')
                else:
                    input_shape = (3, 512, 512)  # 默认值
            else:
                input_shape = (3, 512, 512)  # 默认值
        except Exception as e:
            logger.warning(f'Cannot get input shape from dataset: {e}, '
                           f'using default shape (3, 512, 512)')
            input_shape = (3, 512, 512)

    logger.info(f'Calculating FLOPs with input shape: {input_shape}')

    # 准备模型
    device = args.device
    if device == 'cuda' and torch.cuda.is_available():
        model = model.cuda()
    else:
        model = model.cpu()
        device = 'cpu'

    model = revert_sync_batchnorm(model)

    # 准备数据
    result = {
        'ori_shape': input_shape[-2:],
        'pad_shape': input_shape[-2:],
    }

    data_batch = {
        'inputs': [torch.randn(1, *input_shape)],
        'data_samples': [SegDataSample(metainfo=result)]
    }

    # 使用数据预处理器
    if hasattr(model, 'data_preprocessor'):
        data = model.data_preprocessor(data_batch)
        inputs = data['inputs']
    else:
        inputs = data_batch['inputs']

    # 计算FLOPs
    try:
        model.eval()

        # 处理不支持FLOPs计算的模型
        unsupported_heads = ['MaskFormerHead', 'Mask2FormerHead']
        if hasattr(model, 'decode_head') and hasattr(model.decode_head, 'type'):
            if model.decode_head.type in unsupported_heads:
                logger.warning(f'{model.decode_head.type} is not fully supported for FLOPs calculation. '
                               'Results may be inaccurate.')

        # 计算复杂度
        outputs = get_model_complexity_info(
            model,
            input_shape,
            inputs=inputs,
            show_table=True,  # 显示每层统计
            show_arch=False,
            detailed=True,  # 显示详细信息
            ost=logger,  # 输出到logger
        )

        flops = _format_size(outputs['flops'])
        params = _format_size(outputs['params'])

        # 打印结果
        logger.info('=' * 50)
        logger.info('MODEL COMPLEXITY ANALYSIS')
        logger.info('=' * 50)
        logger.info(f'Input shape: {input_shape}')
        logger.info(f'FLOPs: {flops}')
        logger.info(f'Params: {params}')
        logger.info('=' * 50)

        # 打印详细统计
        if 'layers' in outputs:
            logger.info('\nLayer-wise Statistics:')
            logger.info('-' * 80)
            logger.info('Layer\t\tType\t\tParams\t\tFLOPs')
            logger.info('-' * 80)
            for layer in outputs['layers']:
                logger.info(f"{layer['name']}\t{layer['type']}\t"
                            f"{_format_size(layer['params'])}\t{_format_size(layer['flops'])}")
            logger.info('-' * 80)

        # 计算可训练参数
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        logger.info(f'\nParameter Details:')
        logger.info(f'Total Parameters: {total_params:,}')
        logger.info(f'Trainable Parameters: {trainable_params:,}')
        logger.info(f'Non-trainable Parameters: {total_params - trainable_params:,}')
        logger.info(f'Trainable Ratio: {trainable_params / total_params * 100:.2f}%')
        logger.info('=' * 50)

        return {
            'flops': outputs['flops'],
            'params': outputs['params'],
            'flops_str': flops,
            'params_str': params,
            'total_params': total_params,
            'trainable_params': trainable_params,
            'input_shape': input_shape
        }

    except Exception as e:
        logger.error(f'Error calculating FLOPs: {e}')
        return None


def benchmark_inference_speed(model, input_shape, args, logger):
    """Benchmark model inference speed."""
    logger.info('=' * 50)
    logger.info('INFERENCE SPEED BENCHMARK')
    logger.info('=' * 50)

    # 准备设备
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        logger.warning(f'CUDA is not available, using CPU instead')
        device = torch.device('cpu')

    model = model.to(device)
    model.eval()

    # 禁用梯度计算
    torch.set_grad_enabled(False)

    # 预热
    logger.info(f'Warming up for {args.warmup_iter} iterations...')
    with torch.no_grad():
        for i in range(args.warmup_iter):
            dummy_input = torch.randn(1, *input_shape).to(device)
            _ = model(dummy_input)

    if device.type == 'cuda':
        torch.cuda.synchronize()

    benchmark_results = {}

    # 测试不同batch size
    for batch_size in args.batch_sizes:
        logger.info(f'\nBenchmarking with batch_size={batch_size}...')

        # 准备输入
        dummy_input = torch.randn(batch_size, *input_shape).to(device)

        # 预热
        with torch.no_grad():
            for _ in range(10):
                _ = model(dummy_input)

        if device.type == 'cuda':
            torch.cuda.synchronize()

        # 基准测试
        times = []
        with torch.no_grad():
            for i in range(args.bench_iter):
                start_time = time.perf_counter()
                _ = model(dummy_input)

                if device.type == 'cuda':
                    torch.cuda.synchronize()

                end_time = time.perf_counter()
                times.append((end_time - start_time) * 1000)  # 转换为毫秒

                if (i + 1) % args.log_interval == 0:
                    logger.info(f'  Iteration {i + 1}/{args.bench_iter}: '
                                f'{times[-1]:.2f} ms')

        # 计算统计信息
        times = np.array(times)
        mean_time = np.mean(times)
        std_time = np.std(times)
        min_time = np.min(times)
        max_time = np.max(times)
        p50_time = np.percentile(times, 50)
        p95_time = np.percentile(times, 95)
        p99_time = np.percentile(times, 99)

        # 计算FPS
        fps = 1000 / mean_time if mean_time > 0 else 0
        throughput = batch_size * fps

        logger.info(f'  Batch size: {batch_size}')
        logger.info(f'  Mean inference time: {mean_time:.2f} ± {std_time:.2f} ms')
        logger.info(f'  Min/Max: {min_time:.2f}/{max_time:.2f} ms')
        logger.info(f'  Percentiles - P50: {p50_time:.2f} ms, '
                    f'P95: {p95_time:.2f} ms, P99: {p99_time:.2f} ms')
        logger.info(f'  FPS: {fps:.2f}')
        logger.info(f'  Throughput: {throughput:.2f} samples/sec')

        benchmark_results[batch_size] = {
            'mean_time_ms': mean_time,
            'std_time_ms': std_time,
            'min_time_ms': min_time,
            'max_time_ms': max_time,
            'p50_time_ms': p50_time,
            'p95_time_ms': p95_time,
            'p99_time_ms': p99_time,
            'fps': fps,
            'throughput': throughput
        }

    return benchmark_results


def profile_model(model, input_shape, args, logger):
    """使用PyTorch profiler进行详细性能分析"""
    if not args.profile:
        return None

    logger.info('\n' + '=' * 50)
    logger.info('PYTORCH PROFILER ANALYSIS')
    logger.info('=' * 50)

    device = torch.device(args.device)
    model = model.to(device)
    model.eval()

    dummy_input = torch.randn(1, *input_shape).to(device)

    # 预热
    with torch.no_grad():
        for _ in range(10):
            _ = model(dummy_input)

    if device.type == 'cuda':
        torch.cuda.synchronize()

    # 运行profiler
    with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA if device.type == 'cuda' else None
            ],
            record_shapes=True,
            profile_memory=True,
            with_stack=True,
            with_flops=True
    ) as prof:
        with torch.no_grad():
            for _ in range(10):
                _ = model(dummy_input)
                if device.type == 'cuda':
                    torch.cuda.synchronize()

    # 保存profiler结果
    profiler_file = osp.join(args.work_dir or '.', 'profiler_result.json')
    prof.export_chrome_trace(profiler_file)
    logger.info(f'Profiler trace saved to: {profiler_file}')

    # 打印关键统计信息
    logger.info('\nProfiler Summary:')
    logger.info(
        str(prof.key_averages().table(sort_by="cuda_time_total" if device.type == 'cuda' else "cpu_time_total")))

    return prof


def get_memory_usage(model, input_shape, args, logger):
    """获取内存使用情况"""
    logger.info('\n' + '=' * 50)
    logger.info('MEMORY USAGE ANALYSIS')
    logger.info('=' * 50)

    device = torch.device(args.device)
    model = model.to(device)

    # 模型参数内存
    param_memory = 0
    for param in model.parameters():
        param_memory += param.nelement() * param.element_size()

    # 模型缓冲区内存
    buffer_memory = 0
    for buffer in model.buffers():
        buffer_memory += buffer.nelement() * buffer.element_size()

    # 前向传播内存估计
    dummy_input = torch.randn(1, *input_shape).to(device)
    model.eval()

    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()

        with torch.no_grad():
            output = model(dummy_input)
            torch.cuda.synchronize()

        peak_memory = torch.cuda.max_memory_allocated() / 1024 ** 2  # MB
        current_memory = torch.cuda.memory_allocated() / 1024 ** 2  # MB

        logger.info(f'GPU Memory Usage:')
        logger.info(f'  Peak allocated: {peak_memory:.2f} MB')
        logger.info(f'  Current allocated: {current_memory:.2f} MB')
        logger.info(f'  Model parameters: {param_memory / 1024 ** 2:.2f} MB')
        logger.info(f'  Model buffers: {buffer_memory / 1024 ** 2:.2f} MB')
    else:
        import psutil
        process = psutil.Process()
        memory_info = process.memory_info()
        logger.info(f'CPU Memory Usage:')
        logger.info(f'  RSS: {memory_info.rss / 1024 ** 2:.2f} MB')
        logger.info(f'  VMS: {memory_info.vms / 1024 ** 2:.2f} MB')
        logger.info(f'  Model parameters: {param_memory / 1024 ** 2:.2f} MB')
        logger.info(f'  Model buffers: {buffer_memory / 1024 ** 2:.2f} MB')

    return {
        'param_memory_mb': param_memory / 1024 ** 2,
        'buffer_memory_mb': buffer_memory / 1024 ** 2
    }


def print_summary(complexity_info, benchmark_results, memory_info, args, logger):
    """打印性能分析总结"""
    logger.info('\n' + '=' * 50)
    logger.info('PERFORMANCE SUMMARY')
    logger.info('=' * 50)

    if complexity_info:
        logger.info(f'Model Complexity:')
        logger.info(f'  FLOPs: {complexity_info["flops_str"]}')
        logger.info(f'  Parameters: {complexity_info["params_str"]}')
        logger.info(
            f'  Trainable Ratio: {complexity_info["trainable_params"] / complexity_info["total_params"] * 100:.2f}%')

    if benchmark_results:
        logger.info(f'\nInference Speed (on {args.device.upper()}):')
        for batch_size, results in benchmark_results.items():
            logger.info(f'  Batch size {batch_size}:')
            logger.info(f'    Mean time: {results["mean_time_ms"]:.2f} ms')
            logger.info(f'    FPS: {results["fps"]:.2f}')
            logger.info(f'    Throughput: {results["throughput"]:.2f} samples/sec')

    if memory_info:
        logger.info(f'\nMemory Usage:')
        logger.info(f'  Parameters: {memory_info["param_memory_mb"]:.2f} MB')
        logger.info(f'  Buffers: {memory_info["buffer_memory_mb"]:.2f} MB')
        if 'gpu_peak_mb' in memory_info:
            logger.info(f'  GPU Peak: {memory_info["gpu_peak_mb"]:.2f} MB')

    # 计算性能评分
    if complexity_info and benchmark_results and 1 in benchmark_results:
        flops_g = complexity_info['flops'] / 1e9
        params_m = complexity_info['params'] / 1e6
        fps = benchmark_results[1]['fps']

        # 简单的性能评分
        if flops_g > 0 and fps > 0:
            efficiency_score = fps / (flops_g * params_m) * 1000
            logger.info(f'\nEfficiency Score: {efficiency_score:.2f} '
                        f'(higher is better)')

    logger.info('=' * 50)


def save_benchmark_results(complexity_info, benchmark_results, memory_info,
                           cfg, args, save_path):
    """保存基准测试结果到文件"""
    import json
    import datetime

    results = {
        'timestamp': datetime.datetime.now().isoformat(),
        'config': args.config,
        'checkpoint': args.checkpoint,
        'device': args.device,
        'input_shape': complexity_info['input_shape'] if complexity_info else None,
        'complexity': {
            'flops': complexity_info['flops'] if complexity_info else None,
            'flops_str': complexity_info['flops_str'] if complexity_info else None,
            'params': complexity_info['params'] if complexity_info else None,
            'params_str': complexity_info['params_str'] if complexity_info else None,
            'total_params': complexity_info['total_params'] if complexity_info else None,
            'trainable_params': complexity_info['trainable_params'] if complexity_info else None,
        } if complexity_info else None,
        'benchmark': benchmark_results,
        'memory': memory_info,
        'args': vars(args)
    }

    with open(save_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)

    return results


def main():
    args = parse_args()

    # 加载配置
    cfg = Config.fromfile(args.config)
    cfg.launcher = args.launcher
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)

    # 工作目录优先级: CLI参数 > 配置文件 > 默认
    if args.work_dir is not None:
        cfg.work_dir = args.work_dir
    elif cfg.get('work_dir', None) is None:
        cfg.work_dir = osp.join('./work_dirs',
                                osp.splitext(osp.basename(args.config))[0])

    cfg.load_from = args.checkpoint

    if args.show or args.show_dir:
        cfg = trigger_visualization_hook(cfg, args)

    if args.tta:
        cfg.test_dataloader.dataset.pipeline = cfg.tta_pipeline
        cfg.tta_model.module = cfg.model
        cfg.model = cfg.tta_model

    # 为评估器添加输出目录
    if args.out is not None:
        cfg.test_evaluator['output_dir'] = args.out
        cfg.test_evaluator['keep_results'] = True

    # 确保工作目录存在
    os.makedirs(cfg.work_dir, exist_ok=True)

    # 创建Runner
    runner = Runner.from_cfg(cfg)
    logger = runner.logger

    # 性能分析
    complexity_info = None
    benchmark_results = None
    memory_info = None

    if args.benchmark:
        logger.info('=' * 50)
        logger.info('PERFORMANCE BENCHMARK')
        logger.info('=' * 50)

        # 获取模型
        model = runner.model

        # 获取输入形状
        if args.input_shape is not None:
            if len(args.input_shape) == 1:
                input_shape = (3, args.input_shape[0], args.input_shape[0])
            elif len(args.input_shape) == 2:
                input_shape = (3,) + tuple(args.input_shape)
            else:
                raise ValueError('Invalid input shape, expected 1 or 2 values')
        else:
            # 尝试从配置中获取
            try:
                from mmseg.datasets import build_dataset
                test_dataset = build_dataset(cfg.test_dataloader.dataset)
                if len(test_dataset) > 0:
                    data_info = test_dataset.get_data_info(0)
                    if 'img' in data_info:
                        if 'shape' in data_info:
                            h, w = data_info['shape'][:2]
                        elif 'ori_shape' in data_info:
                            h, w = data_info['ori_shape'][:2]
                        else:
                            h, w = 512, 512
                        input_shape = (3, h, w)
                        logger.info(f'Using input shape from dataset: {input_shape}')
                    else:
                        input_shape = (3, 512, 512)
                else:
                    input_shape = (3, 512, 512)
            except Exception as e:
                logger.warning(f'Cannot get input shape from dataset: {e}, '
                               f'using default shape (3, 512, 512)')
                input_shape = (3, 512, 512)

        # 1. 计算模型复杂度
        logger.info('\n[1/4] Calculating model complexity...')
        complexity_info = calculate_model_complexity(cfg, model, args, logger)

        # 2. 推理速度基准测试
        logger.info('\n[2/4] Benchmarking inference speed...')
        benchmark_results = benchmark_inference_speed(model, input_shape, args, logger)

        # 3. 内存使用分析
        logger.info('\n[3/4] Analyzing memory usage...')
        memory_info = get_memory_usage(model, input_shape, args, logger)

        # 4. 详细性能分析（可选）
        if args.profile:
            logger.info('\n[4/4] Running detailed profiler...')
            profile_model(model, input_shape, args, logger)

        # 打印总结
        print_summary(complexity_info, benchmark_results, memory_info, args, logger)

        # 保存结果
        save_path = osp.join(cfg.work_dir, 'benchmark_results.json')
        results = save_benchmark_results(
            complexity_info, benchmark_results, memory_info, cfg, args, save_path
        )
        logger.info(f'\nBenchmark results saved to: {save_path}')

        # 保存markdown格式报告
        md_path = osp.join(cfg.work_dir, 'benchmark_report.md')
        with open(md_path, 'w') as f:
            f.write(f'# Model Benchmark Report\n\n')
            f.write(f'- **Config**: {args.config}\n')
            f.write(f'- **Checkpoint**: {args.checkpoint}\n')
            f.write(f'- **Date**: {results["timestamp"]}\n')
            f.write(f'- **Device**: {args.device.upper()}\n\n')

            if complexity_info:
                f.write('## Model Complexity\n\n')
                f.write(f'| Metric | Value |\n')
                f.write(f'|--------|-------|\n')
                f.write(f'| Input Shape | {input_shape} |\n')
                f.write(f'| FLOPs | {complexity_info["flops_str"]} |\n')
                f.write(f'| Parameters | {complexity_info["params_str"]} |\n')
                f.write(f'| Total Parameters | {complexity_info["total_params"]:,} |\n')
                f.write(f'| Trainable Parameters | {complexity_info["trainable_params"]:,} |\n')
                f.write(
                    f'| Trainable Ratio | {complexity_info["trainable_params"] / complexity_info["total_params"] * 100:.2f}% |\n\n')

            if benchmark_results:
                f.write('## Inference Speed\n\n')
                f.write(f'| Batch Size | Mean Time (ms) | FPS | Throughput (samples/sec) |\n')
                f.write(f'|------------|----------------|-----|--------------------------|\n')
                for bs, res in benchmark_results.items():
                    f.write(f'| {bs} | {res["mean_time_ms"]:.2f} | {res["fps"]:.2f} | {res["throughput"]:.2f} |\n')
                f.write('\n')

        logger.info(f'Markdown report saved to: {md_path}')

        logger.info('=' * 50)
        logger.info('Starting model testing...')
        logger.info('=' * 50)

    # 开始测试
    runner.test()


if __name__ == '__main__':
    main()