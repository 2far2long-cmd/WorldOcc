# Copyright (c) OpenMMLab. All rights reserved.
import glob
import os
import re
from os import path as osp

import mmcv
import torch
from mmcv.image import tensor2imgs

from mmdet3d.models import (Base3DDetector)
import pickle
import shutil
import tempfile
import time

import mmcv
import torch
import torch.distributed as dist
from mmcv.image import tensor2imgs
from mmcv.runner import get_dist_info

from mmdet.core import encode_mask_results


FLUSH_INTERVAL = 50  # flush results to disk every N batches to limit per-GPU memory


def _lazy_init_tmpdir(tmpdir, rank, world_size):
    """Lazily initialize tmpdir for file_collect mode. Returns (tmpdir, was_created)."""
    if tmpdir is not None:
        mmcv.mkdir_or_exist(tmpdir)
        return tmpdir, False
    # Use os.makedirs(exist_ok=True) which is atomic across processes on Linux.
    t = osp.join('.dist_test', 'file_collect_shared')
    os.makedirs(t, exist_ok=True)
    return t, True


def _collect_file_chunks(tmpdir, world_size, dataset_size, rank):
    """Rank 0 loads chunk files from all ranks and interleaves them.

    Non-rank-0 ranks return immediately (no-op).
    Chunk files are deleted after loading.
    """
    if rank != 0:
        return []
    print(f'\n[file_collect] Loading chunk files from {world_size} ranks...')
    all_rank_results = []
    for r in range(world_size):
        chunk_files = glob.glob(osp.join(tmpdir, f'part_{r}_chunk_*.pkl'))
        chunk_files.sort(key=lambda f: int(re.search(r'chunk_(\d+)', f).group(1)))
        rank_data = []
        for cf in chunk_files:
            chunk = mmcv.load(cf)
            rank_data.extend(chunk)
            os.remove(cf)
        print(f'[file_collect]   rank {r}: {len(rank_data)} results ({len(chunk_files)} chunks)')
        all_rank_results.append(rank_data)

    # Handle potentially different per-rank sizes by interleaving available data
    per_rank_sizes = [len(r) for r in all_rank_results]
    if len(set(per_rank_sizes)) > 1:
        print(f'[file_collect] WARNING: unequal per-rank sizes: {per_rank_sizes}')
    total = sum(per_rank_sizes)
    print(f'[file_collect] Interleaving {total} samples (dataset={dataset_size})...')
    max_per_rank = max(per_rank_sizes)
    ordered = [None] * total
    idx = 0
    for j in range(max_per_rank):
        for r in range(world_size):
            if j < len(all_rank_results[r]):
                ordered[idx] = all_rank_results[r][j]
                idx += 1

    # Trim to actual dataset size (DistributedSampler may pad)
    ordered = ordered[:dataset_size]
    # Safety: filter any remaining None values
    ordered = [x for x in ordered if x is not None]
    print(f'[file_collect] Collection complete: {len(ordered)} samples')
    shutil.rmtree(tmpdir, ignore_errors=True)
    return ordered

def _dump_i2world_pred(result, out_npz_dir):
    """Stream ii-world future-occupancy predictions to per-anchor npz.

    Avoids accumulating every sample's ``pred_futu_semantics`` in RAM (the
    whole 6019-sample val set is ~46 GB).  Saves the 1/2/3 s targets
    (future frames +2/+4/+6) as ``<val_index:06d>.npz['pred']`` [3,200,200,16].
    """
    import numpy as np
    res_list = result if isinstance(result, list) else [result]
    for r in res_list:
        if 'pred_futu_semantics' not in r:
            continue
        idx = int(r['index'][0])
        pred = np.asarray(r['pred_futu_semantics'][0], dtype=np.uint8)
        if pred.shape[0] < 6:
            continue
        np.savez_compressed(os.path.join(out_npz_dir, f'{idx:06d}.npz'),
                            pred=pred[[1, 3, 5]])


def single_gpu_test(model,
                    data_loader,
                    show=False,
                    out_dir=None,
                    show_score_thr=0.3,
                    batch_size=1,
                    out_npz_dir=None,
                    ):
    """Test model with single gpu.

    This method tests model with single gpu and gives the 'show' option.
    By setting ``show=True``, it saves the visualization results under
    ``out_dir``.

    Args:
        model (nn.Module): Model to be tested.
        data_loader (nn.Dataloader): Pytorch data loader.
        show (bool, optional): Whether to save viualization results.
            Default: True.
        out_dir (str, optional): The path to save visualization results.
            Default: None.

    Returns:
        list[dict]: The prediction results.
    """
    model.eval()
    results = []
    dataset = data_loader.dataset
    prog_bar = mmcv.ProgressBar(len(dataset))
    for i, data in enumerate(data_loader):
        with torch.no_grad():
            result = model(return_loss=False, rescale=True, **data)

        if show:
            # Visualize the results of MMDetection3D model
            # 'show_results' is MMdetection3D visualization API
            models_3d = (Base3DDetector)
            if isinstance(model.module, models_3d):
                model.module.show_results(
                    data,
                    result,
                    out_dir=out_dir,
                    show=show,
                    score_thr=show_score_thr)
            # Visualize the results of MMDetection model
            # 'show_result' is MMdetection visualization API
            else:
                batch_size = len(result)
                if batch_size == 1 and isinstance(data['img'][0],
                                                  torch.Tensor):
                    img_tensor = data['img'][0]
                else:
                    img_tensor = data['img'][0].data[0]
                img_metas = data['img_metas'][0].data[0]
                imgs = tensor2imgs(img_tensor, **img_metas[0]['img_norm_cfg'])
                assert len(imgs) == len(img_metas)

                for i, (img, img_meta) in enumerate(zip(imgs, img_metas)):
                    h, w, _ = img_meta['img_shape']
                    img_show = img[:h, :w, :]

                    ori_h, ori_w = img_meta['ori_shape'][:-1]
                    img_show = mmcv.imresize(img_show, (ori_w, ori_h))

                    if out_dir:
                        out_file = osp.join(out_dir, img_meta['ori_filename'])
                    else:
                        out_file = None

                    model.module.show_result(
                        img_show,
                        result[i],
                        show=show,
                        out_file=out_file,
                        score_thr=show_score_thr)
        if out_npz_dir is not None:
            import os as _os
            _os.makedirs(out_npz_dir, exist_ok=True)
            _dump_i2world_pred(result, out_npz_dir)
            # keep only the small index info, never the big semantics arrays
            _rl = result if isinstance(result, list) else [result]
            results.extend({'index': r['index']} for r in _rl
                           if 'index' in r)
        else:
            results.extend(result)

        # batch_size = len(result)
        for _ in range(batch_size):
            prog_bar.update()
    return results


def multi_gpu_test(model, data_loader, tmpdir=None, gpu_collect=False, batch_size=1, file_collect=False):
    """Test model with multiple gpus.

    This method tests model with multiple gpus and collects the results
    under two different modes: gpu and cpu modes. By setting 'gpu_collect=True'
    it encodes results to gpu tensors and use gpu communication for results
    collection. On cpu mode it saves the results on different gpus to 'tmpdir'
    and collects them by the rank 0 worker.

    When file_collect=True, results are flushed to disk incrementally during
    inference (every FLUSH_INTERVAL batches) to avoid OOM on large datasets,
    then reloaded from disk before collection.

    Args:
        model (nn.Module): Model to be tested.
        data_loader (nn.Dataloader): Pytorch data loader.
        tmpdir (str): Path of directory to save the temporary results from
            different gpus under cpu mode.
        gpu_collect (bool): Option to use either gpu or cpu to collect results.
        file_collect (bool): Use file-based (disk-flushing) collection.

    Returns:
        list: The prediction results.
    """
    model.eval()
    results = []
    dataset = data_loader.dataset
    rank, world_size = get_dist_info()
    if rank == 0:
        prog_bar = mmcv.ProgressBar(len(dataset))
    time.sleep(2)  # This line can prevent deadlock problem in some cases.

    _tmpdir_initialized = False
    chunk_idx = 0

    for i, data in enumerate(data_loader):
        with torch.no_grad():
            result = model(return_loss=False, rescale=True, **data)

        results.extend(result)

        if rank == 0:
            for _ in range(batch_size * world_size):
                prog_bar.update()

        # Flush to disk periodically to keep per-GPU memory bounded
        if file_collect and len(results) >= FLUSH_INTERVAL:
            if not _tmpdir_initialized:
                tmpdir, _tmpdir_initialized = _lazy_init_tmpdir(tmpdir, rank, world_size)
            chunk_file = osp.join(tmpdir, f'part_{rank}_chunk_{chunk_idx}.pkl')
            with open(chunk_file + '.tmp', 'wb') as f:
                pickle.dump(results, f)
            os.rename(chunk_file + '.tmp', chunk_file)
            results = []
            chunk_idx += 1

    # Flush remaining results
    if file_collect and results:
        if not _tmpdir_initialized:
            tmpdir, _tmpdir_initialized = _lazy_init_tmpdir(tmpdir, rank, world_size)
        chunk_file = osp.join(tmpdir, f'part_{rank}_chunk_{chunk_idx}.pkl')
        with open(chunk_file + '.tmp', 'wb') as f:
            pickle.dump(results, f)
        os.rename(chunk_file + '.tmp', chunk_file)
        results = []

    # Sync all ranks before collection (prevent race on tmpdir cleanup)
    if file_collect:
        dist.barrier()

    # collect results from all ranks
    if file_collect and _tmpdir_initialized:
        # Chunk files were flushed during inference; rank 0 collects all.
        # Non-rank-0 ranks return None immediately (no cross-rank sync needed).
        results = _collect_file_chunks(tmpdir, world_size, len(dataset), rank)
    elif gpu_collect:
        results = collect_results_gpu(results, len(dataset))
    elif file_collect:
        results = collect_results_cpu_file(results, len(dataset), tmpdir)
    else:
        results = collect_results_cpu(results, len(dataset), tmpdir)
    return results


def _interleave_results(parts, size, tmpdir):
    """Load part files one at a time and interleave results to reduce peak memory."""
    all_parts = [mmcv.load(osp.join(tmpdir, f'part_{i}.pkl')) for i in parts]
    total = sum(len(p) for p in all_parts)
    ordered_results = [None] * total
    idx = 0
    for j in range(max(len(p) for p in all_parts)):
        for i in range(len(parts)):
            if j < len(all_parts[i]):
                ordered_results[idx] = all_parts[i][j]
                idx += 1
    return ordered_results[:size]


def collect_results_cpu(result_part, size, tmpdir=None):
    rank, world_size = get_dist_info()
    # create a tmp dir if it is not specified
    if tmpdir is None:
        MAX_LEN = 512
        # 32 is whitespace
        dir_tensor = torch.full((MAX_LEN, ),
                                32,
                                dtype=torch.uint8,
                                device='cuda')
        if rank == 0:
            mmcv.mkdir_or_exist('.dist_test')
            tmpdir = tempfile.mkdtemp(dir='.dist_test')
            tmpdir = torch.tensor(
                bytearray(tmpdir.encode()), dtype=torch.uint8, device='cuda')
            dir_tensor[:len(tmpdir)] = tmpdir
        dist.broadcast(dir_tensor, 0)
        tmpdir = dir_tensor.cpu().numpy().tobytes().decode().rstrip()
    else:
        mmcv.mkdir_or_exist(tmpdir)
    # dump the part result to the dir
    mmcv.dump(result_part, osp.join(tmpdir, f'part_{rank}.pkl'))
    dist.barrier()
    # collect all parts
    if rank != 0:
        return None
    else:
        try:
            ordered_results = _interleave_results(
                list(range(world_size)), size, tmpdir)
        except Exception as e:
            raise RuntimeError(
                f'Failed to collect results from {tmpdir}: {e}')
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)
        return ordered_results


def collect_results_cpu_file(result_part, size, tmpdir=None):
    """File-based CPU collect without NCCL broadcast/barrier.
    Each rank writes its results to disk; rank 0 polls for all part files.
    Uses atomic write (tmp + rename) to avoid partial file reads.
    """
    rank, world_size = get_dist_info()
    if tmpdir is None:
        tmpdir = '.dist_test'
        mmcv.mkdir_or_exist(tmpdir)
        if rank == 0:
            tmpdir = tempfile.mkdtemp(dir=tmpdir)
            dir_file = osp.join('.dist_test', 'tmpdir_path.pkl')
            with open(dir_file + '.tmp', 'wb') as f:
                pickle.dump(tmpdir, f)
            os.rename(dir_file + '.tmp', dir_file)
        else:
            dir_file = osp.join('.dist_test', 'tmpdir_path.pkl')
            while not osp.exists(dir_file):
                time.sleep(1)
            tmpdir = mmcv.load(dir_file)
    else:
        mmcv.mkdir_or_exist(tmpdir)
    part_file = osp.join(tmpdir, f'part_{rank}.pkl')
    with open(part_file + '.tmp', 'wb') as f:
        pickle.dump(result_part, f)
    os.rename(part_file + '.tmp', part_file)
    if rank == 0:
        for i in range(world_size):
            f = osp.join(tmpdir, f'part_{i}.pkl')
            while not osp.exists(f):
                time.sleep(1)
        try:
            ordered_results = _interleave_results(
                list(range(world_size)), size, tmpdir)
        except Exception as e:
            raise RuntimeError(
                f'Failed to collect results from {tmpdir}: {e}')
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)
        return ordered_results
    else:
        return None


def collect_results_gpu(result_part, size):
    rank, world_size = get_dist_info()
    # dump result part to tensor with pickle
    part_tensor = torch.tensor(
        bytearray(pickle.dumps(result_part)), dtype=torch.uint8, device='cuda')
    # gather all result part tensor shape
    shape_tensor = torch.tensor(part_tensor.shape, device='cuda')
    shape_list = [shape_tensor.clone() for _ in range(world_size)]
    dist.all_gather(shape_list, shape_tensor)
    # padding result part tensor to max length
    shape_max = torch.tensor(shape_list).max()
    part_send = torch.zeros(shape_max, dtype=torch.uint8, device='cuda')
    part_send[:shape_tensor[0]] = part_tensor
    part_recv_list = [
        part_tensor.new_zeros(shape_max) for _ in range(world_size)
    ]
    # gather all result part
    dist.all_gather(part_recv_list, part_send)

    if rank == 0:
        # load parts one at a time to reduce peak memory
        part_0 = pickle.loads(part_recv_list[0][:shape_list[0][0]].cpu().numpy().tobytes())
        num_per_rank = len(part_0)
        total = num_per_rank * world_size
        ordered_results = [None] * total
        for j, item in enumerate(part_0):
            ordered_results[j * world_size] = item
        del part_0
        for i in range(1, world_size):
            part = pickle.loads(
                part_recv_list[i][:shape_list[i][0]].cpu().numpy().tobytes())
            for j, item in enumerate(part):
                ordered_results[j * world_size + i] = item
            del part
        # the dataloader may pad some samples
        ordered_results = ordered_results[:size]
        return ordered_results
