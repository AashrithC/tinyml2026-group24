"""Pause at the native dense Llama decoder-layer boundary with the full prompt shape."""
import torch


def owned_tensor_bytes(tensors):
    unique = {}
    for tensor in tensors:
        if isinstance(tensor, torch.Tensor):
            storage = tensor.untyped_storage()
            unique[storage.data_ptr()] = storage.nbytes()
    return sum(unique.values())


class LayerPrompt:
    def __init__(self, engine, selected_id):
        self.engine = engine
        runner = engine.driver_worker.model_runner
        self.model = runner.model
        groups, self.batch = engine.scheduler.schedule()
        assert len(groups) == 1 and self.batch.prompt_run and not self.batch.ignored_seq_groups
        self.group, = self.batch.scheduled_seq_groups
        self.seq, = self.group.get_seqs()
        assert self.group.request_id == selected_id and self.seq.get_output_len() == 0
        self.pages = list(groups[0].retrieval_block_tables[self.seq.seq_id])
        engine.scheduler.running.remove(self.group)
        self.ids, self.meta, self.params = runner.prepare_input_tensors(groups, True)
        assert self.meta.is_prompt and self.ids.numel() == self.seq.get_prompt_len()
        self.hidden = self.model.model.embed_tokens(self.ids)
        self.first_layer = 0
        self.layers = len(self.model.model.layers)
        assert self.layers == 32
        self.scratch_bytes = owned_tensor_bytes(vars(self.meta.activation_buffer).values())
        self.hidden_bytes = owned_tensor_bytes([self.hidden])

    def advance(self, width):
        body = self.model.model
        start = self.first_layer
        end = min(start + width, self.layers)
        assert 0 <= start < end
        for i in range(start, end):
            self.hidden = body.layers[i](self.hidden, self.meta)
        self.first_layer = end
        if end < self.layers:
            torch.cuda.synchronize()
            assert self.seq.get_output_len() == 0
            return (start,end), None
        for lo in range(0, self.hidden.size(0), body.model_config.chunk_prefill_size):
            hi = min(lo + body.model_config.chunk_prefill_size, self.hidden.size(0))
            self.hidden[lo:hi,:] = body.norm(self.hidden[lo:hi,:])
        logits = self.model.lm_head(self.hidden[self.meta.cu_seqlens[1:]-1,:])
        token = int(self.model.sample(self.ids, logits, self.meta, self.params).item())
        self.engine.scheduler.running.append(self.group)
        self.engine._process_model_outputs([token], self.batch)
        assert self.seq.get_output_len() == 1 and self.seq.get_last_token_id() == token
        return (start,end), token
