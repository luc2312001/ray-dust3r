# Copyright (C) 2022-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).

"""CroCo attention and transformer blocks for calibrated ray encodings."""

import torch.nn as nn

from .blocks import Attention, CrossAttention, DropPath, Mlp


class RayAttention(Attention):

    def __init__(self, dim, rope=None, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0.):
        super().__init__(dim, rope=rope, num_heads=num_heads, qkv_bias=qkv_bias,
                         attn_drop=attn_drop, proj_drop=proj_drop)
        self.depth_proj = nn.Linear(dim, 2) if getattr(rope, 'predict_depth', False) else None

    def forward(self, x, xpos, pos_context=None):
        B, N, C = x.shape

        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).transpose(1,3)
        q, k, v = [qkv[:,:,i] for i in range(3)]
        # q,k,v = qkv.unbind(2)  # make torchscript happy (cannot use tensor as tuple)

        inverse_output = None
        if hasattr(self.rope, 'apply_attention'):
            q, k, v, inverse_output = self.rope.apply_attention(
                q, k, v, xpos, xpos, query_context=pos_context, key_context=pos_context,
                query_features=x, key_features=x, depth_q_proj=self.depth_proj,
                depth_k_proj=self.depth_proj)
        elif self.rope is not None:
            q = self.rope(q, xpos)
            k = self.rope(k, xpos)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = attn @ v
        if inverse_output is not None:
            x = inverse_output(x)
        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

class RayBlock(nn.Module):

    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm, rope=None):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = RayAttention(dim, rope=rope, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x, xpos, pos_context=None):
        x = x + self.drop_path(self.attn(self.norm1(x), xpos, pos_context))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x

class RayCrossAttention(CrossAttention):

    def __init__(self, dim, rope=None, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0.):
        super().__init__(dim, rope=rope, num_heads=num_heads, qkv_bias=qkv_bias,
                         attn_drop=attn_drop, proj_drop=proj_drop)
        self.depth_proj_q = nn.Linear(dim, 2) if getattr(rope, 'predict_depth', False) else None
        self.depth_proj_k = nn.Linear(dim, 2) if getattr(rope, 'predict_depth', False) else None

    def forward(self, query, key, value, qpos, kpos, q_context=None, k_context=None):
        B, Nq, C = query.shape
        Nk = key.shape[1]
        Nv = value.shape[1]

        q = self.projq(query).reshape(B,Nq,self.num_heads, C// self.num_heads).permute(0, 2, 1, 3)
        k = self.projk(key).reshape(B,Nk,self.num_heads, C// self.num_heads).permute(0, 2, 1, 3)
        v = self.projv(value).reshape(B,Nv,self.num_heads, C// self.num_heads).permute(0, 2, 1, 3)

        inverse_output = None
        if hasattr(self.rope, 'apply_attention'):
            q, k, v, inverse_output = self.rope.apply_attention(
                q, k, v, qpos, kpos, query_context=q_context, key_context=k_context,
                query_features=query, key_features=key, depth_q_proj=self.depth_proj_q,
                depth_k_proj=self.depth_proj_k)
        elif self.rope is not None:
            q = self.rope(q, qpos)
            k = self.rope(k, kpos)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = attn @ v
        if inverse_output is not None:
            x = inverse_output(x)
        x = x.transpose(1, 2).reshape(B, Nq, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

class RayDecoderBlock(nn.Module):

    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm, norm_mem=True, rope=None):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = RayAttention(dim, rope=rope, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        self.cross_attn = RayCrossAttention(dim, rope=rope, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.norm3 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        self.norm_y = norm_layer(dim) if norm_mem else nn.Identity()

    def forward(self, x, y, xpos, ypos, x_context=None, y_context=None):
        x = x + self.drop_path(self.attn(self.norm1(x), xpos, x_context))
        y_ = self.norm_y(y)
        x = x + self.drop_path(self.cross_attn(self.norm2(x), y_, y_, xpos, ypos,
                                               x_context, y_context))
        x = x + self.drop_path(self.mlp(self.norm3(x)))
        return x, y


# patch embedding
