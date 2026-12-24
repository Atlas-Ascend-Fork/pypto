#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software and/or it is licensed under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License).
# Please refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""
Run pld.get_topology on the default group and dump str(Topology).

One process per rank; every rank prints its snapshot report.
"""

import multiprocessing as mp

from distributed_config import DistributedConfig, collect_process_errors
import pypto_pro.language.distribute as pld
import pytest
import torch.distributed as dist


def topology_worker(worker_params):
    config, logical_rank_id = worker_params
    config.init_hccl_comm(logical_rank_id)
    group = dist.distributed_c10d._get_default_group()
    topo = pld.get_topology(group)
    layer_ids = [layer.id for layer in topo.layers]
    assert layer_ids == sorted(layer_ids), f"[rank {logical_rank_id}] layers out of order: {layer_ids}"
    for layer in topo.layers:
        assert list(layer.ranks) == sorted(layer.ranks), (
            f"[rank {logical_rank_id}] layer {layer.id} ranks out of order: {layer.ranks}")
        dst_ranks = [link.dst.rank for link in layer.links]
        assert dst_ranks == sorted(dst_ranks), (
            f"[rank {logical_rank_id}] layer {layer.id} links out of order: {dst_ranks}")
    print(f"[rank {logical_rank_id}]\n{topo}", flush=True)
    dist.destroy_process_group()


def _spawn(worker, world_size):
    mp.set_start_method('spawn', force=True)
    config = DistributedConfig(world_size=world_size)

    processes = []
    for i in range(config.world_size):
        p = mp.Process(target=worker, args=([config, i],))
        p.start()
        processes.append(p)
    for p in processes:
        p.join()

    collect_process_errors(processes, None)


@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_get_topology():
    _spawn(topology_worker, 4)


def main():
    test_get_topology()


if __name__ == '__main__':
    main()
