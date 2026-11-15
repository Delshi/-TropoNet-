"""Transactional training with sparse parameters, per-epoch validation and checkpoints.

Rewinding preserves prior logs and checkpoints. Attempt wall times remain
separate from committed training-step time. Checkpoints stream to disk.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import time
import traceback
import uuid

SCHEMA = 'M509_paper_benchmark_v1'


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def _atomic(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name('.' + path.name + '.' + uuid.uuid4().hex + '.tmp')
    # Leave an incomplete temporary on failure; never remove the last good file.
    with temporary.open('wb') as stream:
        writer(stream)
        stream.flush()
        os.fsync(stream.fileno())
    for attempt in range(7):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            if attempt == 6:
                raise
            time.sleep(.025 * 2**attempt)


def _write_json(path, value):
    content = (json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + '\n').encode('utf-8')
    _atomic(path, lambda stream: stream.write(content))


def _atomic_copy(source, destination):
    def copy(stream):
        with Path(source).open('rb') as original:
            shutil.copyfileobj(original, stream, length=1024*1024)
    _atomic(destination, copy)


def _append(path, value):
    with Path(path).open('a', encoding='utf-8', newline='\n') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')
        stream.flush()


def _rows(path):
    if not Path(path).exists():
        return []
    lines = Path(path).read_text(encoding='utf-8').splitlines()
    result = []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            result.append(json.loads(line))
        except json.JSONDecodeError:
            # An interrupted final write is archived intact before prefix repair.
            if i != len(lines)-1:
                raise
    return result


def _source_hashes():
    from .provenance import source_inventory
    return source_inventory()['files_sha256']


def _prior_cost(directory, arm):
    guards = [r for r in _rows(directory.parent / 'guard_sessions.jsonl') if r.get('arm') == arm]
    if guards:
        return sum(float(r['elapsed_seconds']) for r in guards), 'previous parent guard wall + current child wall'
    sessions = list((directory / 'sessions').glob('*.json'))
    return sum(float(json.loads(p.read_text(encoding='utf-8')).get('elapsed_seconds', 0))
               for p in sessions), 'previous child attempt wall + current child wall; interrupted heartbeat may be a lower bound'


def _rewind(directory, step, session_id):
    archive = directory / 'rewinds' / session_id
    archive.mkdir(parents=True, exist_ok=False)
    saved = {}
    for name in ('steps.jsonl', 'validation.jsonl', 'topology.jsonl', 'runtime.json', 'completion.json'):
        path = directory / name
        if path.exists():
            shutil.copy2(path, archive / name)
            saved[name] = _sha(archive / name)
    for name in ('last.pt', 'best.pt'):
        path = directory / 'checkpoints' / name
        if path.exists():
            target = archive / 'checkpoints' / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            saved['checkpoints/' + name] = _sha(target)
    # Keep old event files intact and start a clean active TensorBoard trajectory.
    if (directory / 'tensorboard').exists():
        (directory / 'tensorboard').rename(archive / 'tensorboard')
    for name in ('steps.jsonl', 'validation.jsonl', 'topology.jsonl'):
        kept = [r for r in _rows(archive / name) if int(r['step']) <= step]
        raw = ''.join(json.dumps(r, ensure_ascii=False, allow_nan=False) + '\n' for r in kept).encode('utf-8')
        _atomic(directory / name, lambda stream, raw=raw: stream.write(raw))
    # An old completion marker must not describe the restarted trajectory.
    if (directory / 'completion.json').exists():
        (directory / 'completion.json').rename(archive / 'completion_original.json')
    _write_json(archive / 'rewind.json', dict(resume_step=step, utc=_utc(), archived_sha256=saved,
        reason='Explicit checkpoint resume: future log tail is preserved here, not mixed into the active trajectory.'))
    return archive


def train(directory, data_root, config, arm, device='cuda', resume=None, stop_after=None):
    """Run production CUDA only. ``stop_after`` is an absolute completed step."""
    return _run(directory, data_root, config, arm, device, resume, stop_after)


def _run(directory, data_root, config, arm, device='cuda', resume=None, stop_after=None,
         *, _test_hooks=None):
    # Private injected hooks are for bounded CPU correctness tests, never production.
    from .config import ARMS, config_hash, load_config
    supplied = dict(config)
    parent_source = supplied.pop('_source_hash', None)
    config = load_config(overrides=supplied)
    if arm not in ARMS:
        raise ValueError('Unknown compact learning arm')
    if _test_hooks is None and (device != 'cuda' or not os.environ.get('TROPONET_MEMORY_GUARDED')):
        raise RuntimeError('Production training requires CUDA inside the guarded parent')
    directory = Path(directory).resolve()
    if not resume and directory.exists() and any(directory.iterdir()):
        raise FileExistsError('Existing branch requires explicit checkpoint resume')
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'checkpoints').mkdir(exist_ok=True)
    (directory / 'sessions').mkdir(exist_ok=True)
    paid_before, clock_scope = _prior_cost(directory, arm)
    session_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') + '_' + uuid.uuid4().hex[:10]
    started = time.perf_counter()
    phases = dict(setup=0., training_and_diagnostics=0., validation=0., checkpoint=0., logging=0.)
    step = 0
    progress = None
    status, error = 'running', None
    identity = None
    best = None
    last_validation = None
    total_steps = 0
    session_path = directory / 'sessions' / (session_id + '.json')

    def elapsed():
        return time.perf_counter()-started

    def wall():
        return paid_before+elapsed()

    def session_record():
        return dict(schema=SCHEMA, arm=arm, session_id=session_id, utc=_utc(), status=status,
            error=error, step=step, total_steps=total_steps, elapsed_seconds=elapsed(),
            wall_seconds=wall(), wall_clock_scope=clock_scope, phase_seconds=dict(phases),
            identity=identity, test_hooks_used=_test_hooks is not None)

    _write_json(session_path, session_record())
    try:
        import numpy as np
        import torch
        from torch.nn import functional as F
        from tqdm.auto import tqdm
        from . import data as data_module
        from . import models

        hooks = _test_hooks or {}
        torch.set_num_threads(config['threads'])
        torch.use_deterministic_algorithms(config['deterministic'])
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = config['deterministic']
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        target = torch.device(device)
        if target.type == 'cuda':
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA is required and unavailable')
            if target.index is None:
                target = torch.device('cuda', torch.cuda.current_device())
            torch.cuda.set_per_process_memory_fraction(min(1., config['gpu_limit_gib']*2**30 /
                torch.cuda.get_device_properties(target).total_memory), target)
            torch.cuda.reset_peak_memory_stats(target)
        random.seed(config['seed'])
        np.random.seed(config['seed'] % 2**32)
        torch.manual_seed(config['seed'])
        if target.type == 'cuda':
            torch.cuda.manual_seed_all(config['seed'])
        dataset = hooks.get('load', data_module.load)(data_root,
            config['validation_size'], config['split_seed'])
        batch_fn = hooks.get('batch', data_module.batch_for_step)
        evaluation_fn = hooks.get('evaluation', data_module.evaluation_batch)
        train_count, validation_count = len(dataset['train'][1]), len(dataset['validation'][1])
        steps_per_epoch = train_count // config['batch_size']
        if steps_per_epoch < 1 or validation_count < 1:
            raise ValueError('Empty training epoch or validation set')
        total_steps = config['epochs']*steps_per_epoch
        if stop_after is not None and (type(stop_after) is not int or not 1 <= stop_after <= total_steps):
            raise ValueError('stop_after must be within the immutable training horizon')
        endpoint = total_steps if stop_after is None else stop_after
        source = _source_hashes()
        identity = dict(schema=SCHEMA, arm=arm, config_sha256=config_hash(config),
            data_sha256=_digest(dataset['metadata']), source_sha256=_digest(source),
            parent_source_sha256=parent_source, total_steps=total_steps,
            steps_per_epoch=steps_per_epoch, train_count=train_count,
            validation_count=validation_count, torch_version=torch.__version__,
            numpy_version=np.__version__, device_type=target.type,
            cudnn_version=torch.backends.cudnn.version() if target.type == 'cuda' else None,
            cuda_version=torch.version.cuda if target.type == 'cuda' else None,
            testing=_test_hooks is not None)
        if target.type == 'cuda' and _test_hooks is None:
            from .sparse.cusparse_spmm import library_info
            native = library_info()
            identity['native_sparse'] = dict(version=list(native['version']), algorithm=native['algorithm'],
                                             dll_sha256=_sha(native['path']))
        model = hooks.get('model', lambda: models.build(config,arm))().to(target)
        parameters = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
        optimizer = models.optimizer(model,config) if _test_hooks is None else torch.optim.Adam([p for _, p in parameters], lr=config['lr'],
            betas=tuple(config['betas']), eps=config['eps'], weight_decay=config['weight_decay'], foreach=False)
        topology = models.scheduler(model,optimizer,config,total_steps,arm) if _test_hooks is None else None
        if arm in ('cooperation','random_tree','full') and not resume and _test_hooks is None:
            calibration=models.calibrate(model,dataset,config,target)
            _write_json(directory/'calibration.json',calibration)
        best_reference = None

        def cpu_tree(value):
            if isinstance(value, torch.Tensor):
                return value.detach().to('cpu', copy=True)
            if isinstance(value, dict):
                return {k: cpu_tree(v) for k, v in value.items()}
            if isinstance(value, list):
                return [cpu_tree(v) for v in value]
            if isinstance(value, tuple):
                return tuple(cpu_tree(v) for v in value)
            return value

        def save_checkpoint(save_best=False):
            nonlocal best_reference
            tick = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            payload = dict(schema=SCHEMA, identity=identity, config=config,
                data_metadata=dataset['metadata'], source_hashes=source,
                model=cpu_tree(model.state_dict()), optimizer=cpu_tree(optimizer.state_dict()),
                topology=cpu_tree(topology.state_dict()) if topology is not None else None,
                step=step, best=best, best_reference=best_reference,
                last_validation=last_validation, wall_seconds=wall(),
                rng=dict(python=random.getstate(), numpy=np.random.get_state(),
                    torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all() if target.type == 'cuda' else []))
            if save_best:
                # Last always references an immutable version. An alias or later
                # last-save failure cannot destroy its previous validation-best.
                version = directory / 'checkpoints' / f'best_step_{step:08d}_{session_id}.pt'
                if version.exists():
                    raise FileExistsError(version)
                _atomic(version, lambda stream: torch.save(payload, stream))
                best_reference = dict(step=best['step'], sha256=_sha(version), path=version.name)
                payload['best_reference'] = best_reference
            _atomic(directory / 'checkpoints/last.pt', lambda stream: torch.save(payload, stream))
            if save_best:
                _atomic_copy(version, directory / 'checkpoints/best.pt')
            phases['checkpoint'] += time.perf_counter()-tick

        if resume:
            chosen = directory / 'checkpoints' / (str(resume)+'.pt') if str(resume) in ('last', 'best') else Path(resume).resolve()
            if chosen not in (directory / 'checkpoints/last.pt', directory / 'checkpoints/best.pt'):
                raise ValueError('Resume only this branch last or best checkpoint')
            chosen_name = chosen.name
            committed_best = None
            if chosen_name == 'best.pt':
                # best.pt is a convenience alias. A crash can leave it stale
                # after last atomically committed a newer immutable best.
                committed_path = directory / 'checkpoints/last.pt'
                if not committed_path.is_file():
                    raise ValueError('Best resume requires a committed last checkpoint; orphan best files are not selected')
                committed = torch.load(committed_path, map_location='cpu', weights_only=False)
                if committed.get('schema') != SCHEMA or committed.get('identity') != identity:
                    raise ValueError('Checkpoint source/config/data/environment/horizon identity mismatch')
                committed_best = committed.get('best')
                best_reference = committed.get('best_reference')
                name = best_reference.get('path', '') if best_reference else ''
                chosen = directory / 'checkpoints' / name
                if (committed_best is None or not name or Path(name).name != name
                        or not chosen.is_file() or best_reference.get('step') != committed_best['step']
                        or _sha(chosen) != best_reference['sha256']):
                    raise ValueError('Committed best reference is missing or changed')
                del committed
            payload = torch.load(chosen, map_location='cpu', weights_only=False)
            if payload.get('schema') != SCHEMA or payload.get('identity') != identity:
                raise ValueError('Checkpoint source/config/data/environment/horizon identity mismatch')
            step = int(payload['step'])
            if not 0 <= step <= endpoint:
                raise ValueError('Requested endpoint precedes checkpoint step')
            best, last_validation = payload['best'], payload['last_validation']
            if chosen_name == 'best.pt':
                if best is None or best['step'] != step or best != committed_best:
                    raise ValueError('Best checkpoint does not describe its own validation endpoint')
            else:
                best_reference = payload.get('best_reference')
                if best is not None:
                    name = best_reference.get('path', '') if best_reference else ''
                    candidate = directory / 'checkpoints' / name
                    if (not name or Path(name).name != name or not candidate.is_file()
                            or best_reference.get('step') != best['step']
                            or _sha(candidate) != best_reference['sha256']):
                        raise ValueError('The last checkpoint immutable best version is missing or changed')
            if _test_hooks is None:
                if topology is not None: topology.close()
                model.restore(payload['model'],target)
                optimizer=models.optimizer(model,config)
                topology=models.scheduler(model,optimizer,config,total_steps,arm,initialize=False)
                parameters=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
            else:
                model.load_state_dict(payload['model'])
            optimizer.load_state_dict(payload['optimizer'])
            if topology is not None:topology.load_state_dict(payload['topology'])
            random.setstate(payload['rng']['python']); np.random.set_state(payload['rng']['numpy'])
            torch.set_rng_state(payload['rng']['torch'])
            if target.type == 'cuda':
                torch.cuda.set_rng_state_all(payload['rng']['cuda'])
            archived = _rewind(directory, step, session_id)
            if best_reference:
                _atomic_copy(directory / 'checkpoints' / best_reference['path'], directory / 'checkpoints/best.pt')
            if chosen_name == 'best.pt':
                # The immutable best predates its own SHA. Re-serialize last
                # with the recovered self-reference before any new update.
                save_checkpoint()
            else:
                _atomic_copy(archived / 'checkpoints' / chosen_name, directory / 'checkpoints/last.pt')
            del payload
        else:
            _write_json(directory / 'identity.json', identity)
            _write_json(directory / 'config.json', config)
            _write_json(directory / 'data_provenance.json', dataset['metadata'])
            _write_json(directory / 'source_hashes.json', source)
            _write_json(directory / 'inventory.json', models.inventory(model,topology) if _test_hooks is None else
                        dict(trainable_parameters=sum(p.numel() for _, p in parameters), testing=True))

        progress = hooks.get('progress', tqdm)(total=total_steps, initial=step, unit='batch', desc=arm)
        phases['setup'] += elapsed()-sum(phases.values())

        def validate():
            nonlocal best, last_validation
            tick = time.perf_counter()
            model.eval()
            loss_sum, hits, count = 0., 0, 0
            with torch.inference_mode():
                for start in range(0, validation_count, config['validation_batch_size']):
                    x, y = evaluation_fn(dataset, start, config['validation_batch_size'], target)
                    logits = model(x)
                    loss = F.cross_entropy(logits, y, reduction='none')
                    values = torch.stack((loss.double().sum(), (logits.argmax(1) == y).sum().double())).cpu().tolist()
                    loss_sum += values[0]; hits += int(values[1]); count += len(y)
            if count != validation_count:
                raise AssertionError('Validation coverage mismatch')
            score = dict(step=step, accuracy=hits/count, loss=loss_sum/count)
            if not math.isfinite(score['loss']):
                raise FloatingPointError('Nonfinite validation loss')
            improved = best is None or (score['accuracy'], -score['loss']) > (best['accuracy'], -best['loss'])
            if improved:
                best = score
            phases['validation'] += time.perf_counter()-tick
            last_validation = dict(**score, epoch=step//steps_per_epoch, examples=count,
                is_best=improved, wall_seconds=wall(), wall_clock_scope=clock_scope, session_id=session_id)
            _append(directory / 'validation.jsonl', last_validation)
            save_checkpoint(save_best=improved)
            model.train()

        model.train()
        while step < endpoint:
            tick = time.perf_counter()
            ratio=config['lr_min_ratio']+(1-config['lr_min_ratio'])*.5*(1+math.cos(math.pi*step/max(1,total_steps-1)))
            for group in optimizer.param_groups:group['lr']=config['lr']*ratio
            x, y, indices = batch_fn(dataset, config, step, target)
            optimizer.zero_grad(set_to_none=True)
            if topology is not None: topology.before_step()
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            if any(p.grad is None for _, p in parameters):
                raise RuntimeError('Missing trainable gradient before Adam')
            if not bool(torch.stack([torch.isfinite(loss.detach())] +
                    [torch.isfinite(p.grad).all() for _, p in parameters]).all().item()):
                raise FloatingPointError('Nonfinite loss/gradient before Adam; no optimizer update committed')
            diagnose = (step+1) % config['diagnostics_interval'] == 0
            old_values = [p.detach().clone() for _, p in parameters] if diagnose else None
            diagnostic = {}
            if diagnose:
                vals, names = [], []
                for name, p in parameters:
                    if p.grad is None:
                        raise RuntimeError('Missing gradient for ' + name)
                    names.append(name)
                    vals.append(torch.stack((p.detach().square().mean(), p.grad.detach().square().mean(), p.detach().mean())))
                table = torch.stack(vals).cpu().tolist()
                diagnostic['parameters'] = {name: dict(weight_rms=math.sqrt(a), gradient_rms=math.sqrt(b), mean=c)
                                            for name, (a,b,c) in zip(names, table)}
            optimizer.step()
            scalars = torch.stack((loss.detach(), (logits.argmax(1) == y).float().mean())).cpu().tolist()
            if not all(math.isfinite(v) for v in scalars):
                raise FloatingPointError('Nonfinite training metrics')
            if diagnose:
                norms = torch.stack([torch.stack((p.grad.detach().square().sum(),
                    (p.detach()-old).square().sum())) for (_,p),old in zip(parameters,old_values)]).sum(0).cpu().tolist()
                diagnostic['gradient_norm'], diagnostic['update_norm'] = [math.sqrt(v) for v in norms]
                del old_values
            event=topology.after_step() if topology is not None else None
            if event is not None:
                _append(directory/'topology.jsonl',event)
                parameters=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
            mechanism=models.diagnostics(model,topology) if _test_hooks is None else {}
            step += 1
            phases['training_and_diagnostics'] += time.perf_counter()-tick
            tick = time.perf_counter()
            row = dict(step=step, epoch=step/steps_per_epoch, loss=scalars[0], accuracy=scalars[1],
                learning_rate=optimizer.param_groups[0]['lr'], wall_seconds=wall(),
                wall_clock_scope=clock_scope, session_id=session_id,
                batch_indices_sha256=hashlib.sha256(np.asarray(indices, dtype='<i8').tobytes()).hexdigest(),
                diagnostics=diagnostic,mechanisms=mechanism)
            _append(directory / 'steps.jsonl', row)
            progress.update(1)
            progress.set_postfix(loss=f'{scalars[0]:.4f}', accuracy=f'{100*scalars[1]:.1f}%', epoch=f'{step/steps_per_epoch:.2f}')
            phases['logging'] += time.perf_counter()-tick
            if step % steps_per_epoch == 0:
                validate()
            elif step % config['checkpoint_interval'] == 0 or step == endpoint:
                save_checkpoint()
            # Independent heartbeat is never removed by checkpoint rewind.
            if (step % config['diagnostics_interval'] == 0 or step % steps_per_epoch == 0
                    or step % config['checkpoint_interval'] == 0 or step == endpoint):
                _write_json(session_path, session_record())

        if step == total_steps and (last_validation is None or last_validation['step'] != step):
            validate()
        # Even a no-op resume leaves a durable last checkpoint and matching best.
        save_checkpoint()
        progress.close(); progress = None
        if step == total_steps and (best is None or not (directory / 'checkpoints/best.pt').is_file()):
            raise RuntimeError('Completion requires a saved validation-best checkpoint')
        if topology is not None: topology.close()
        status = 'completed' if step == total_steps else 'stopped'
        if _test_hooks is None:_write_json(directory/'inventory_final.json',models.inventory(model,topology))
        result = dict(schema=SCHEMA, completed=step == total_steps, arm=arm, step=step,
            total_steps=total_steps, steps_per_epoch=steps_per_epoch, best=best,
            last_validation=last_validation, wall_seconds=wall(), wall_clock_scope=clock_scope,
            attempt_wall_seconds=elapsed(), phase_seconds=dict(phases), session_id=session_id,
            identity=identity, checkpoint_last_sha256=_sha(directory / 'checkpoints/last.pt'),
            checkpoint_best_sha256=_sha(directory / 'checkpoints/best.pt') if best else None,
            cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(target) if target.type == 'cuda' else 0,
            cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(target) if target.type == 'cuda' else 0)
        _write_json(directory / 'runtime.json', result)
        if result['completed']:
            _write_json(directory / 'completion.json', result)
        return result
    except BaseException:
        status, error = 'failed', traceback.format_exc()
        raise
    finally:
        if progress is not None:
            progress.close()
        _write_json(session_path, session_record())
