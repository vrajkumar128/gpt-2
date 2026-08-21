import torch
import torch.nn as nn

class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out,
                 context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert (d_out % num_heads == 0), \
            "d_out must be divisible by num_heads"
        
        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        self.query_proj = nn.Linear(d_in, d_out, bias=qkv_bias) # map from embedding space into query space
        self.key_proj = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.value_proj = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer(
            'mask',
            torch.triu(torch.ones(context_length, context_length),
                       diagonal=1)
        )

    def forward(self, x):
        b, num_tokens, d_in = x.shape
        queries = self.query_proj(x)
        keys = self.key_proj(x)
        values = self.value_proj(x)

        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)

        queries = queries.transpose(1, 2)
        keys = keys.transpose(1, 2)
        values = values.transpose(1, 2)

        attn_scores = queries @ keys.transpose(2, 3)
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]

        attn_scores.masked_fill_(mask_bool, -torch.inf)
        attn_weights = torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)

        context_vecs = (attn_weights @ values).transpose(1, 2)
        context_vecs = context_vecs.contiguous().view(b, num_tokens, self.d_out)
        context_vecs = self.out_proj(context_vecs)

        return context_vecs
        
# inputs = torch.tensor(
#     [[0.43, 0.15, 0.89], # Your     (x^1)
#      [0.55, 0.87, 0.66], # journey  (x^2)
#      [0.57, 0.85, 0.64], # starts   (x^3)
#      [0.22, 0.58, 0.33], # with     (x^4)
#      [0.77, 0.25, 0.10], # one      (x^5)
#      [0.05, 0.80, 0.55]] # step     (x^6)
# )

# d_in = inputs.shape[1]
# batch = torch.stack((inputs, inputs), dim=0)

# torch.manual_seed(123)
# batch_size, context_length, d_in = batch.shape
# d_out = 2

# mha = MultiHeadAttention(d_in, d_out, context_length, 0.0, num_heads=2)
# context_vecs = mha(batch)

# print(context_vecs)
# print(context_vecs.shape)

# mha = MultiHeadAttention(d_in, 768, 1024, 0.0, num_heads=12)
# context_vecs = mha(batch)

# print(context_vecs)
# print(context_vecs.shape)