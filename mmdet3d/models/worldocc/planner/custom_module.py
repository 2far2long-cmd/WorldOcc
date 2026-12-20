"""CustomTransformerDecoder ported from ResWorld (mmcv TransformerLayerSequence)."""
import torch
import torch.nn as nn

from mmcv.cnn.bricks.transformer import TransformerLayerSequence
from mmcv.cnn.bricks.registry import TRANSFORMER_LAYER_SEQUENCE


@TRANSFORMER_LAYER_SEQUENCE.register_module()
class CustomTransformerDecoder(TransformerLayerSequence):
    """DETR3D-style decoder: applies each layer to the query in sequence."""

    def __init__(self, *args, return_intermediate=False, **kwargs):
        super(CustomTransformerDecoder, self).__init__(*args, **kwargs)
        self.return_intermediate = return_intermediate
        self.fp16_enabled = False

    def forward(self,
                query,
                key=None,
                value=None,
                query_pos=None,
                key_pos=None,
                attn_masks=None,
                key_padding_mask=None,
                *args,
                **kwargs):
        intermediate = []
        for layer in self.layers:
            query = layer(
                query=query,
                key=key,
                value=value,
                query_pos=query_pos,
                key_pos=key_pos,
                attn_masks=attn_masks,
                key_padding_mask=key_padding_mask,
                *args,
                **kwargs)
            if self.return_intermediate:
                intermediate.append(query)
        if self.return_intermediate:
            return torch.stack(intermediate)
        return query
