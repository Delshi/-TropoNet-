"""CIFAR-10 split, /255 inputs, crop/flip augmentation and reproducible batch streams.

Resume replays CPU RNG draws rather than model operations.
"""
import numpy as np
import torch
from .reference import data as legacy
ARCHIVE_NAME = 'cifar-10-binary.tar.gz'
ARCHIVE_MD5 = legacy.MD5

def load(root, validation_size, split_seed):
    data = legacy.load(root, validation_size, split_seed)
    data['metadata']['ordinary_stream_scheme'] = 'legacy_v022'
    return data

def _normalize(images, metadata):
    if metadata['input_range'] != [0.,1.]:
        raise ValueError('Require historical /255 preprocessing')
    return np.ascontiguousarray(images.astype(np.float32)/np.float32(255.))

def batch_for_step(data, config, step, device):
    signature = (config['seed'],config['batch_size'])
    cache = data.get('_ordinary')
    if cache is None or cache['signature'] != signature or cache['step'] > step:
        cache = dict(signature=signature,step=0,
                     stream=legacy.Streams(len(data['train'][1]),config['seed'],scheme='legacy_v022'))
        data['_ordinary'] = cache
    stream = cache['stream']; size=config['batch_size']
    while cache['step'] < step:
        stream.train(size)
        torch.randint(9,(size,2),generator=stream.ordinary_aug)
        torch.rand(size,generator=stream.ordinary_aug)
        cache['step'] += 1
    ids = stream.train(size)
    x,y = legacy.batch(data,'train',ids,device,stream.ordinary_aug)
    cache['step'] += 1
    return x,y,ids.numpy().copy()

def evaluation_batch(data,start,count,device):
    ids=torch.arange(start,min(start+count,len(data['validation'][1])))
    return legacy.batch(data,'validation',ids,device)
