"""Warm-up-controlled ordinary-step and inference measurements, no rewiring."""
import hashlib, json, math, os, statistics, time
from pathlib import Path
from .workflow import read, digest, write_json

def write_new(path, value):
    if path.exists():
        raise FileExistsError(path)
    write_json(path, value)

def summarize(milliseconds, batch_size):
    if not milliseconds or any(not math.isfinite(x) or x <= 0 for x in milliseconds):
        raise ValueError('Latencies must be positive and finite')
    ordered = sorted(milliseconds)
    position = .95 * (len(ordered) - 1)
    lower = math.floor(position)
    p95 = ordered[lower] + (ordered[min(lower + 1, len(ordered) - 1)] - ordered[lower]) * (position - lower)
    mean = statistics.mean(milliseconds)
    return dict(mean_ms=mean, median_ms=statistics.median(milliseconds), p95_ms=p95,
                sample_sd_ms=statistics.stdev(milliseconds) if len(milliseconds) > 1 else None,
                batches=len(milliseconds), images_per_second=1000 * batch_size / mean)

def worker(output):
    if not os.environ.get('TROPONET_MEMORY_GUARDED'):
        raise RuntimeError('A memory-guarded parent must launch the worker')
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    from .workflow import install_backend
    adapter = install_backend()
    import gc
    import torch
    from torch.nn import functional as F
    from . import models, data
    request = read(output / 'request.json')
    cfg = request['config']
    if digest(request['checkpoint_path']) != request['checkpoint_sha256']:
        raise ValueError('Checkpoint changed after planning')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required; no CPU fallback for measurements')
    torch.set_num_threads(cfg['threads'])
    torch.use_deterministic_algorithms(cfg['deterministic'])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device('cuda', torch.cuda.current_device())
    properties = torch.cuda.get_device_properties(device)
    torch.cuda.set_per_process_memory_fraction(min(1., cfg['gpu_limit_gib'] * 2**30 / properties.total_memory), device)
    setup_started = time.perf_counter()
    payload = torch.load(request['checkpoint_path'], map_location='cpu', weights_only=False, mmap=True)
    if payload['config'] != cfg:
        raise ValueError('Checkpoint config differs from completed branch')
    dataset = data.load(request['data_directory'], cfg['validation_size'], cfg['split_seed'])
    batch_cfg = dict(cfg, batch_size=request['batch_size'])
    x, y, indices = data.batch_for_step(dataset, batch_cfg, 0, device)
    input_sha = hashlib.sha256(x.detach().cpu().numpy().tobytes()).hexdigest()
    labels_sha = hashlib.sha256(y.detach().cpu().numpy().tobytes()).hexdigest()
    del dataset
    gc.collect()
    torch.cuda.synchronize(device)
    setup_seconds = time.perf_counter() - setup_started
    results = {}
    for mode in request['modes']:
        mode_setup = time.perf_counter()
        model = models.build(cfg, request['arm']).to(device)
        model.restore(payload['model'], device)
        optimizer = None
        if mode == 'training':
            optimizer = models.optimizer(model, cfg)
            optimizer.load_state_dict(payload['optimizer'])
            model.train()
        else:
            model.eval()
        final_value = [None]

        def operation():
            final_value[0] = None
            if mode == 'inference':
                with torch.inference_mode():
                    final_value[0] = model(x)
            else:
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(x), y)
                loss.backward()
                optimizer.step()
                final_value[0] = loss.detach()

        torch.cuda.synchronize(device)
        mode_setup_seconds = time.perf_counter() - mode_setup
        warm_start = time.perf_counter()
        for _ in range(request['warmup']):
            operation()
        torch.cuda.synchronize(device)
        warm_seconds = time.perf_counter() - warm_start
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        gc.collect()
        # Keep warmed allocator blocks: reserved baseline and peak explicitly
        # include this cache; allocated peak measures live tensors.
        torch.cuda.synchronize(device)
        allocated_baseline = torch.cuda.memory_allocated(device)
        reserved_baseline = torch.cuda.memory_reserved(device)
        torch.cuda.reset_peak_memory_stats(device)
        latencies = []
        for _ in range(request['iterations']):
            torch.cuda.synchronize(device)
            started = time.perf_counter()
            operation()
            torch.cuda.synchronize(device)
            latencies.append((time.perf_counter() - started) * 1000)
        result = summarize(latencies, request['batch_size'])
        result.update(latencies_ms=latencies, warmup_seconds=warm_seconds,
                      mode_setup_seconds=mode_setup_seconds,
                      cuda_allocated_baseline_bytes=allocated_baseline,
                      cuda_reserved_baseline_bytes=reserved_baseline,
                      cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                      cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
        result['cuda_peak_increment_bytes'] = result['cuda_peak_allocated_bytes'] - allocated_baseline
        result['cuda_reserved_peak_increment_bytes'] = result['cuda_peak_reserved_bytes'] - reserved_baseline
        # Check after reading the peaks so the audit itself is not charged to
        # the measured model region; invalid numerical work is never reported.
        if final_value[0] is None or not bool(torch.isfinite(final_value[0]).all()):
            raise FloatingPointError('Nonfinite benchmark output or training loss')
        result['final_output_finite'] = True
        results[mode] = result
        del optimizer, model, operation, final_value
        gc.collect()
        torch.cuda.empty_cache()
    from .sparse.cusparse_spmm import library_info
    result = dict(request=request, results=results, common_setup_seconds=setup_seconds,
                  checkpoint_step=payload['step'], input_sha256=input_sha, labels_sha256=labels_sha,
                  input_indices_sha256=hashlib.sha256(indices.tobytes()).hexdigest(),
                  hardware=dict(gpu=properties.name, capability=list(torch.cuda.get_device_capability(device)),
                                total_vram_bytes=properties.total_memory, torch=torch.__version__,
                                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                                visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                                native_cusparse=library_info()),
                  portability=adapter, checkpoint_unchanged=digest(request['checkpoint_path']) == request['checkpoint_sha256'])
    if not result['checkpoint_unchanged']:
        raise RuntimeError('Checkpoint changed during profiling')
    write_new(output / 'measurements.json', result)
    return 0
