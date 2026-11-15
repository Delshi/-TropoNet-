"""Post-training evaluation on the untouched official CIFAR-10 test set."""
import hashlib, json, os, tarfile, time, uuid
from pathlib import Path
from .provenance import source_inventory
from .workflow import write_json


def validate_run(output, arm):
    """Verify the completed recipe before importing Torch or opening test data."""
    from .config import ARMS, load_config
    output = Path(output)
    if arm not in ARMS:
        raise ValueError('Unknown architecture')
    directory = output / arm
    completion_path = directory / 'completion.json'
    if not completion_path.is_file():
        raise RuntimeError('Finish all training steps before test evaluation')
    completion = json.loads(completion_path.read_text(encoding='utf-8'))
    if not completion.get('completed') or completion.get('arm') != arm:
        raise ValueError('Completion record does not identify a completed matching architecture')
    config = load_config(directory / 'config.json')
    manifest = json.loads((output / 'run_manifest.json').read_text(encoding='utf-8'))
    if config != manifest['config']:
        raise ValueError('Branch configuration differs from the pinned training recipe')
    if manifest['source'] != source_inventory():
        raise RuntimeError('Source differs from the completed training run')
    return config, manifest, completion


def validate_checkpoint(payload, config, manifest, completion, metadata, arm, checkpoint):
    """Reject a different recipe, architecture, source or selected endpoint."""
    if payload.get('config') != config or payload.get('identity', {}).get('arm') != arm:
        raise ValueError('Checkpoint recipe or architecture differs from the completed run')
    if payload.get('source_hashes') != manifest['source']['files_sha256']:
        raise ValueError('Checkpoint sources differ from the pinned run')
    if payload.get('data_metadata') != metadata:
        raise ValueError('Checkpoint data provenance differs from the completed run')
    expected_step = completion['step'] if checkpoint == 'last' else completion['best']['step']
    if payload.get('step') != expected_step:
        raise ValueError('Checkpoint is not the recorded final or validation-best endpoint')


def worker(output,arm,data_root):
    assert os.environ.get('TROPONET_MEMORY_GUARDED')
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    output, data_root = Path(output), Path(data_root)
    cfg, manifest, completion = validate_run(output, arm)
    import gc,numpy as np,torch
    from . import models
    from .data import _normalize,ARCHIVE_NAME,ARCHIVE_MD5
    d=output/arm
    torch.set_num_threads(cfg['threads']);torch.use_deterministic_algorithms(cfg['deterministic'])
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(min(1.,cfg['gpu_limit_gib']*2**30/torch.cuda.get_device_properties(0).total_memory))
    meta=json.loads((d/'data_provenance.json').read_text(encoding='utf-8'));archive=data_root/ARCHIVE_NAME
    with archive.open('rb') as f:
        if hashlib.file_digest(f,'md5').hexdigest()!=ARCHIVE_MD5:raise ValueError('CIFAR checksum mismatch')
    test=None
    with tarfile.open(archive,'r|gz') as source:
        for member in source:
            if member.name!='cifar-10-batches-bin/test_batch.bin':continue
            if not member.isfile() or member.size!=10000*3073:raise ValueError('Invalid test member')
            with source.extractfile(member) as f:raw=f.read(member.size+1)
            if len(raw)!=member.size:raise ValueError('Truncated test member')
            test=np.frombuffer(raw,dtype=np.uint8).reshape(10000,3073);break
    if test is None:raise ValueError('Missing official test member')
    labels=test[:,0].astype(np.int64);images=test[:,1:].reshape(10000,3,32,32)
    if labels.max()>=10:raise ValueError('Invalid labels')
    destination=d/'evaluation';destination.mkdir(exist_ok=True)
    for checkpoint in ('last','best'):
        path=d/'checkpoints'/f'{checkpoint}.pt'
        with path.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
        if digest != completion.get(f'checkpoint_{checkpoint}_sha256'):
            raise ValueError('Checkpoint hash differs from the completed training record')
        if (destination/f'{checkpoint}.json').exists():
            old=json.loads((destination/f'{checkpoint}.json').read_text(encoding='utf-8'))
            if old['checkpoint_sha256']!=digest:raise ValueError('Preserve old test result; checkpoint changed')
            continue
        start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
        payload=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
        validate_checkpoint(payload,cfg,manifest,completion,meta,arm,checkpoint)
        model=models.build(cfg,arm).cuda();model.restore(payload['model'],'cuda');model.eval()
        zs=[]
        with torch.inference_mode():
            for pos in range(0,10000,cfg['validation_batch_size']):
                x=torch.from_numpy(_normalize(images[pos:pos+cfg['validation_batch_size']],meta)).cuda()
                zs.append(model(x).cpu().numpy())
        z=np.concatenate(zs);shift=z.astype(np.float64)-z.max(1,keepdims=True)
        loss=np.log(np.exp(shift).sum(1))-shift[np.arange(len(labels)),labels]
        predictions=z.argmax(1);confusion=np.zeros((10,10),dtype=np.int64);np.add.at(confusion,(labels,predictions),1)
        tmp=destination/f'.{checkpoint}.{uuid.uuid4().hex}.npz';np.savez(tmp,logits=z,labels=labels,loss=loss,confusion=confusion)
        os.replace(tmp,destination/f'{checkpoint}.npz')
        write_json(destination/f'{checkpoint}.json',dict(checkpoint=checkpoint,checkpoint_sha256=digest,step=payload['step'],
            selected_by='last fixed horizon' if checkpoint=='last' else 'validation accuracy, loss tie-break',
            accuracy=float(np.mean(predictions==labels)),loss=float(loss.mean()),examples=10000,seconds=time.perf_counter()-start,
            cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),test_used_for_selection=False,
            labels_sha256=hashlib.sha256(labels.tobytes()).hexdigest(),source_sha256=manifest['source']['source_sha256']))
        del model,payload,z,zs,x;gc.collect();torch.cuda.empty_cache()
