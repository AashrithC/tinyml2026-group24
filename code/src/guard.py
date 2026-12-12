"""Allow a single additional decode slot on an already-owned private physical tail.

The caller first checks the native allocator. If the native check agrees, no
alternative calculation is needed. This restricted decision uses no future stops.
"""


def private_tail_fits(seq, table):
    return bool(table and len(seq.logical_token_blocks) == len(table) and table[-1].ref_count == 1)


def on_native_refusal(group, pool, running_status):
    seqs = group.get_seqs(status=running_status)
    if len(seqs) != 1 or group.prefix is not None or pool.streaming_enabled:
        return False, None, ()
    seq = seqs[0]
    table = pool.block_tables[seq.seq_id]
    return private_tail_fits(seq, table), seq, table
