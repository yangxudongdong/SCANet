import torch
import torch.nn as nn
import torch.nn.functional as F
#from pdb import set_trace as stx
#import numbers
import math
#from einops import rearrange
from torch.autograd import Variable
from thop import profile

##########################################################################

# class FeedForward(nn.Module):
#     def __init__(self, dim, ffn_expansion_factor, bias=False):
#         super().__init__()
#         hidden_features = int(dim * ffn_expansion_factor)
#         self.norm = LayerNorm(dim)
#         self.fc1 = nn.Conv2d(dim, hidden_features, kernel_size=1, bias=bias)
#         self.dwconv = nn.Conv2d(hidden_features, hidden_features, kernel_size=3, stride=1, padding=1,
#                                 groups=hidden_features, bias=bias)
#         self.dwconv1 = nn.Conv2d(hidden_features, hidden_features, kernel_size=7, stride=1, padding=3,
#                                  groups=hidden_features, bias=bias)
#         self.dwconv2 = nn.Conv2d(hidden_features, hidden_features, kernel_size=11, stride=1, padding=5,
#                                  groups=hidden_features, bias=bias)
#
#         self.fc2 = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)
#         self.act = nn.GELU()
#
#     def forward(self, x):
#         x = self.norm(x)
#         x = self.fc1(x)
#         x = self.act(x)
#         res = x
#         x1 = self.dwconv(x)
#         x2 = self.dwconv1(x)
#         x3 = self.dwconv2(x)
#         x = x1 * x2 + x3
#         x = self.act(x) + res
#         x = self.fc2(x)
#         return x

# class FeedForward(nn.Module):
#     def __init__(self, dim, ffn_expansion_factor, bias=False):
#         super().__init__()
#         hidden_features = int(dim * ffn_expansion_factor)
#         self.norm = LayerNorm(dim)
#         self.fc1 = nn.Conv2d(dim, hidden_features * 3, kernel_size=1, bias=bias)
#         self.dwconv1 = nn.Conv2d(hidden_features, hidden_features, kernel_size=3, stride=1, padding=1,
#                                 groups=hidden_features, bias=bias)
#         self.dwconv = nn.Conv2d(hidden_features, hidden_features, kernel_size=1, stride=1, padding=0,
#                                  groups=hidden_features, bias=bias)
#         self.dwconv2 = nn.Conv2d(hidden_features, hidden_features, kernel_size=5, stride=1, padding=2,
#                                  groups=hidden_features, bias=bias)
#
#         self.fc2 = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)
#         self.fct12 = nn.Conv2d(hidden_features * 4, hidden_features, kernel_size=1, bias=bias)
#         self.act = nn.GELU()
#
#     def forward(self, x):
#         x = self.norm(x)
#         x = self.fc1(x)
#         x11, x22, x33 = x.chunk(3, dim=1)
#         x11 = self.act(x11)
#         x22 = self.act(x22)
#         x33 = self.act(x33)
#         #res = x11
#         x1 = self.dwconv(x11)
#         x2 = self.dwconv1(x22)
#         x3 = self.dwconv2(x33)
#         #x = x1 * x2 + x3
#         x111 = torch.cat((x1, x2), 1)
#         x222 = torch.cat((x2, x3), 1)
#         x333 = torch.cat((x111, x222), 1)
#         x333 = self.fct12(x333)
#         x = self.act(x333) * x11
#         #x = self.act(x) + res
#         x = self.fc2(x)
#         return x

# class FeedForward(nn.Module):
#     def __init__(self, dim, ffn_expansion_factor, bias=False):
#         super().__init__()
#         hidden_features = int(dim * ffn_expansion_factor)
#         self.norm = LayerNorm(dim)
#         self.fc1 = nn.Conv2d(dim, hidden_features, kernel_size=1, bias=bias)
#         self.dwconv1 = nn.Conv2d(hidden_features, hidden_features, kernel_size=3, stride=1, padding=1,
#                                 groups=hidden_features, bias=bias)
#         self.dwconv = nn.Conv2d(hidden_features, hidden_features, kernel_size=1, stride=1, padding=0,
#                                  groups=hidden_features, bias=bias)
#         self.dwconv2 = nn.Conv2d(hidden_features, hidden_features, kernel_size=5, stride=1, padding=2,
#                                  groups=hidden_features, bias=bias)
#
#         self.fc2 = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)
#         self.fct12 = nn.Conv2d(hidden_features * 4, hidden_features, kernel_size=1, bias=bias)
#         self.act = nn.GELU()
#
#     def forward(self, x):
#         x = self.norm(x)
#         x = self.fc1(x)
#         #x11, x22, x33 = x.chunk(3, dim=1)
#         #x = self.act(x)
#         #res = x
#         x1 = self.dwconv(x)
#         x2 = self.dwconv1(x)
#         x3 = self.dwconv2(x)
#         #x = x1 * x2 + x3
#         x111 = torch.cat((x1, x2), 1)
#         x222 = torch.cat((x2, x3), 1)
#         x333 = torch.cat((x111, x222), 1)
#         x333 = self.fct12(x333)
#         x = self.act(x333) * x2
#         #x = self.act(x)
#         x = self.fc2(x)
#         return x

class MLPFeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias=False):
        super().__init__()
        hidden_features = int(dim * ffn_expansion_factor)
        self.norm = LayerNorm(dim)
        self.fc1 = nn.Conv2d(dim, hidden_features * 3, kernel_size=1, bias=bias)
        self.dwconv1 = nn.Conv2d(hidden_features, hidden_features, kernel_size=3, stride=1, padding=1,
                                groups=hidden_features, bias=bias)
        self.dwconv = nn.Conv2d(hidden_features, hidden_features, kernel_size=1, stride=1, padding=0,
                                 groups=hidden_features, bias=bias)
        self.dwconv2 = nn.Conv2d(hidden_features, hidden_features, kernel_size=5, stride=1, padding=2,
                                 groups=hidden_features, bias=bias)

        self.fc2 = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)
        self.fct12 = nn.Conv2d(hidden_features * 2, hidden_features, kernel_size=1, bias=bias)
        self.act = nn.GELU()

    def forward(self, x):
        x = self.norm(x)
        x = self.fc1(x)
        x11, x22, x33 = x.chunk(3, dim=1)
        x11 = self.act(x11)
        x22 = self.act(x22)
        x33 = self.act(x33)
        #res = x11
        x1 = self.dwconv(x11)
        x2 = self.dwconv1(x22)
        x3 = self.dwconv2(x33)
        #x = x1 * x2 + x3
        x111 = torch.cat((x1, x2), 1)
        x222 = torch.cat((x2, x3), 1)
        x333 = x111 + x222
        x333 = self.fct12(x333)
        x = self.act(x333) * x11
        #x = self.act(x) + res
        x = self.fc2(x)
        return x



# class FeedForward(nn.Module):
#     def __init__(self, dim, ffn_expansion_factor, bias=False):
#         super().__init__()
#         hidden_features = int(dim * ffn_expansion_factor)
#         self.norm = LayerNorm(dim)
#         self.fc1 = nn.Conv2d(dim, hidden_features, 1, bias=bias)
#         self.dwconv = nn.Conv2d(hidden_features, hidden_features, 3, padding=1, groups=hidden_features, bias=bias)
#         self.fc2 = nn.Conv2d(hidden_features, dim, 1, bias=bias)
#         self.act = nn.GELU()
#
#     def forward(self, x):
#         x = self.norm(x)
#         x = self.fc1(x)
#         x = self.act(x)
#         res = x
#         x = self.dwconv(x)
#         x = self.act(x) + res
#         x = self.fc2(x)
#         return x


# class Attention(nn.Module):
#     def __init__(self, dim, bias=False):
#         super().__init__()
#         self.norm = LayerNorm(dim)
#         self.qk = nn.Conv2d(dim, dim, 1, bias=bias)
#         self.act = nn.GELU()
#         self.dwconv = nn.Conv2d(dim, dim, 11, padding=5, groups=dim, bias=bias)
#
#         self.v = nn.Conv2d(dim, dim, 1)
#         self.proj = nn.Conv2d(dim, dim, 1)
#
#     def forward(self, x):
#         x = self.norm(x)
#         qk = self.qk(x)
#         attn = self.act(qk)
#         attn = self.dwconv(attn)
#         attn = self.act(attn)
#         v = self.v(x)
#         x = attn * v
#         x = self.proj(x)
#         return x

# class Attention(nn.Module):
#     def __init__(self, dim, bias=False):
#         super().__init__()
#         self.norm = LayerNorm(dim)
#         self.qk = nn.Conv2d(dim, dim, 1, bias=bias)
#         self.act = nn.GELU()
#         self.dwconv11 = nn.Conv2d(dim, dim, 11, padding=5, groups=dim, bias=bias)
#         self.dwconv22 = nn.Conv2d(dim, dim, 7, padding=3, groups=dim, bias=bias)
#         self.v = nn.Conv2d(dim, dim, 1, bias=bias)
#         self.proj = nn.Conv2d(dim, dim, 1, bias=bias)
#
#     def forward(self, x):
#         x = self.norm(x)
#         qk = self.qk(x)
#         attn = self.act(qk)
#         attn1 = self.dwconv11(attn)
#         attn1 = self.act(attn1)
#         attn2 = self.dwconv22(attn)
#         attn2 = self.act(attn2)
#         v = self.v(x)
#         x11 = attn1 * v
#         x22 = attn2 * v
#         x = x11 + x22
#         x = self.proj(x)
#         return x


# class Attention(nn.Module):
#     def __init__(self, dim, bias=False):
#         super().__init__()
#         self.norm = LayerNorm(dim)
#         self.qk = nn.Conv2d(dim, dim * 2, 1, bias=bias)
#         self.act = nn.GELU()
#         self.dwconv11 = nn.Conv2d(dim, dim, 11, padding=5, groups=dim, bias=bias)
#         self.dwconv22 = nn.Conv2d(dim, dim, 7, padding=3, groups=dim, bias=bias)
#         self.v = nn.Conv2d(dim, dim, 1, bias=bias)
#         self.proj = nn.Conv2d(dim, dim, 1, bias=bias)
#         self.fccc = nn.Conv2d(dim * 2, dim, 1, bias=bias)
#
#     def forward(self, x):
#         x = self.norm(x)
#         qk = self.qk(x)
#         qk1, qk2 = qk.chunk(2, dim=1)
#         attn11 = self.act(qk1)
#         attn1 = self.dwconv11(attn11)
#         attn1 = self.act(attn1)
#         attn = self.act(qk2)
#         attn2 = self.dwconv22(attn)
#         attn2 = self.act(attn2)
#         v = self.v(x)
#         attn3 = torch.cat((attn1, attn2), 1)
#         attn3 = self.fccc(attn3)
#         #x11 = attn1 * v
#         x = attn3 * v
#         #x = x11 + x22
#         x = self.proj(x)
#         return x

# class Attention(nn.Module):
#     def __init__(self, dim, bias=False):
#         super().__init__()
#         self.norm = LayerNorm(dim)
#         self.qk = nn.Conv2d(dim, dim * 2, 1, bias=bias)
#         self.act = nn.GELU()
#         self.dwconv11 = nn.Conv2d(dim, dim, 11, padding=5, groups=dim, bias=bias)
#         self.dwconv22 = nn.Conv2d(dim, dim, 7, padding=3, groups=dim, bias=bias)
#         self.v = nn.Conv2d(dim, dim, 1, bias=bias)
#         self.proj = nn.Conv2d(dim, dim, 1, bias=bias)
#         self.fccc = nn.Conv2d(dim * 2, dim, 1, bias=bias)
#         self.maxpoool = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)
#
#     def forward(self, x):
#         x = self.norm(x)
#         qk = self.qk(x)
#         qk1, qk2 = qk.chunk(2, dim=1)
#         attn11 = self.act(qk1)
#         attn1 = self.dwconv11(attn11)
#         attn1 = self.act(attn1)
#         attn = self.act(qk2)
#         attn2 = self.dwconv22(attn)
#         attn2 = self.act(attn2)
#         v = self.v(x)
#         attn3 = torch.cat((attn1, attn2), 1)
#         attn3 = self.fccc(attn3)
#         maxpp = self.maxpoool(x)
#         maxpp = self.act(maxpp)
#         #x11 = attn1 * v
#         #x = attn3 * v
#         x = (attn3 + maxpp) * v
#         #x = x11 + x22
#         x = self.proj(x)
#         return x

class SCCAttention(nn.Module):
    def __init__(self, dim, bias=False):
        super().__init__()
        self.norm = LayerNorm(dim)
        self.qk = nn.Conv2d(dim, dim * 2, 1, bias=bias)
        self.act = nn.GELU()
        self.dwconv11 = nn.Conv2d(dim, dim, 11, padding=5, groups=dim, bias=bias)
        self.dwconv22 = nn.Conv2d(dim, dim, 7, padding=3, groups=dim, bias=bias)
        self.v = nn.Conv2d(dim, dim, 1, bias=bias)
        self.proj = nn.Conv2d(dim, dim, 1, bias=bias)
        self.fccc = nn.Conv2d(dim * 2, dim, 1, bias=bias)

        self.paa = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(dim, dim//4, 1, 1, padding=0, bias=bias),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim//4, dim, 1, 1, padding=0, bias=bias),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.norm(x)
        qk = self.qk(x)
        qk1, qk2 = qk.chunk(2, dim=1)
        attn11 = self.act(qk1)
        attn1 = self.dwconv11(attn11)
        attn1 = self.act(attn1)
        attn = self.act(qk2)
        attn2 = self.dwconv22(attn)
        attn2 = self.act(attn2)
        v = self.v(x)
        attn3 = torch.cat((attn1, attn2), 1)
        attn3 = self.fccc(attn3)
        # maxpp = self.maxpoool(x)
        # maxpp = self.act(maxpp)
        #x11 = attn1 * v
        #x = attn3 * v

        res1 = self.paa(x)
        x = attn3 * v + res1 * v
        #x = x11 + x22
        x = self.proj(x)
        return x

# class Attention(nn.Module):
#     def __init__(self, dim, bias=False):
#         super().__init__()
#         self.norm = LayerNorm(dim)
#         self.qk = nn.Conv2d(dim, dim * 2, 1, bias=bias)
#         self.act = nn.GELU()
#         self.dwconv11 = nn.Conv2d(dim, dim, 11, padding=5, groups=dim, bias=bias)
#         self.dwconv22 = nn.Conv2d(dim, dim, 7, padding=3, groups=dim, bias=bias)
#         self.dwconv33 = nn.Conv2d(dim, dim, 9, padding=4, groups=dim, bias=bias)
#         self.v = nn.Conv2d(dim, dim, 1, bias=bias)
#         self.proj = nn.Conv2d(dim, dim, 1, bias=bias)
#         self.fccc = nn.Conv2d(dim * 2, dim, 1, bias=bias)
#
#     def forward(self, x):
#         x = self.norm(x)
#         qk = self.qk(x)
#         qk1, qk2 = qk.chunk(2, dim=1)
#         attn11 = self.act(qk1)
#         attn1 = self.dwconv11(attn11)
#         attn1 = self.act(attn1)
#         attn = self.act(qk2)
#         attn2 = self.dwconv22(attn)
#         attn2 = self.act(attn2)
#         v = self.v(x)
#         attn3 = torch.cat((attn1, attn2), 1)
#         attn3 = self.fccc(attn3)
#         attn4 = self.dwconv33(x)
#         attn4 = self.act(attn4)
#         #x11 = attn1 * v
#         x = (attn3 + attn4) * v
#         #x = x11 + x22
#         x = self.proj(x)
#         return x

# class Attention(nn.Module):
#     def __init__(self, dim, bias=False):
#         super().__init__()
#         self.norm = LayerNorm(dim)
#         self.qk = nn.Conv2d(dim, dim * 2, 1, bias=bias)
#         self.act = nn.GELU()
#         self.dwconv11 = nn.Conv2d(dim, dim, 11, padding=5, groups=dim, bias=bias)
#         self.dwconv22 = nn.Conv2d(dim, dim, 7, padding=3, groups=dim, bias=bias)
#         self.v = nn.Conv2d(dim, dim, 1, bias=bias)
#         self.proj = nn.Conv2d(dim, dim, 1, bias=bias)
#         self.fccc = nn.Conv2d(dim * 2, dim, 1, bias=bias)
#
#     def forward(self, x):
#         x = self.norm(x)
#         qk = self.qk(x)
#         qk1, qk2 = qk.chunk(2, dim=1)
#         attn11 = self.act(qk1)
#         attn1 = self.dwconv11(attn11)
#         attn1 = self.act(attn1)
#         attn = self.act(qk2)
#         attn2 = self.dwconv22(attn)
#         attn2 = self.act(attn2)
#         v = self.v(x)
#         attn3 = torch.cat((attn1, attn2), 1)
#         attn3 = self.fccc(attn3)
#         #x11 = attn1 * v
#         #attn3 = self.act(attn3)
#         x = attn3 * v
#         #x = x11 + x22
#         x = self.proj(x)
#         return x

# class Attention(nn.Module):
#     def __init__(self, dim, bias=False):
#         super().__init__()
#         self.norm = LayerNorm(dim)
#         self.qk = nn.Conv2d(dim, dim * 3, 1, bias=bias)
#         self.act = nn.GELU()
#         self.dwconv11 = nn.Conv2d(dim, dim, 11, padding=5, groups=dim, bias=bias)
#         self.dwconv22 = nn.Conv2d(dim, dim, 7, padding=3, groups=dim, bias=bias)
#         self.dwconv33 = nn.Conv2d(dim, dim, 9, padding=4, groups=dim, bias=bias)
#         self.v = nn.Conv2d(dim, dim, 1, bias=bias)
#         self.proj = nn.Conv2d(dim, dim, 1, bias=bias)
#         self.fccc = nn.Conv2d(dim * 3, dim, 1, bias=bias)
#
#     def forward(self, x):
#         x = self.norm(x)
#         qk = self.qk(x)
#         qk1, qk2, qk3 = qk.chunk(3, dim=1)
#         attn11 = self.act(qk1)
#         attn1 = self.dwconv11(attn11)
#         attn1 = self.act(attn1)
#         attn = self.act(qk2)
#         attn2 = self.dwconv22(attn)
#         attn2 = self.act(attn2)
#         attn4 = self.act(qk3)
#         attn4 = self.dwconv33(attn4)
#         attn4 = self.act(attn4)
#         v = self.v(x)
#         attn3 = torch.cat((attn1, attn2, attn4), 1)
#         attn3 = self.fccc(attn3)
#         #x11 = attn1 * v
#         x = attn3 * v
#         #x = x11 + x22
#         x = self.proj(x)
#         return x


# class Attention(nn.Module):
#     def __init__(self, dim, bias=False):
#         super().__init__()
#         self.norm = LayerNorm(dim)
#         self.qk = nn.Conv2d(dim, dim, 1, bias=bias)
#         self.act = nn.GELU()
#         self.dwconv11 = nn.Conv2d(dim, dim, 11, padding=5, groups=dim, bias=bias)
#         self.dwconv22 = nn.Conv2d(dim, dim, 7, padding=3, groups=dim, bias=bias)
#         self.dwconv33 = nn.Conv2d(dim, dim, 9, padding=4, groups=dim, bias=bias)
#         self.v = nn.Conv2d(dim, dim, 1, bias=bias)
#         self.proj = nn.Conv2d(dim, dim, 1, bias=bias)
#
#     def forward(self, x):
#         x = self.norm(x)
#         qk = self.qk(x)
#         attn = self.act(qk)
#         attn1 = self.dwconv11(attn)
#         attn1 = self.act(attn1)
#         attn2 = self.dwconv22(attn)
#         attn2 = self.act(attn2)
#         attn3 = self.dwconv33(attn)
#         attn3 = self.act(attn3)
#         v = self.v(x)
#         x11 = (attn1 + attn2 + attn3) * v
#         #x22 = attn2 * v
#         #x = x11
#         x = self.proj(x11)
#         return x


class TransformerBlock(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias=False):
        super().__init__()
        self.attn = SCCAttention(dim)
        self.ffn = MLPFeedForward(dim, ffn_expansion_factor, bias)
        layer_scale_init_value = 1e-6
        self.layer_scale_1 = nn.Parameter(
            layer_scale_init_value * torch.ones((dim)), requires_grad=True)
        self.layer_scale_2 = nn.Parameter(
            layer_scale_init_value * torch.ones((dim)), requires_grad=True)

    def forward(self, x):
        x = x + self.layer_scale_1.unsqueeze(-1).unsqueeze(-1) * self.attn(x)
        x = x + self.layer_scale_2.unsqueeze(-1).unsqueeze(-1) * self.ffn(x)
        return x


class LayerNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        self.eps = 1e-6

    def forward(self, x):
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        x = self.weight[:, None, None] * x + self.bias[:, None, None]
        return x




##########################################################################
## Gated-Dconv Feed-Forward Network (GDFN)
# class FeedForward(nn.Module):
#     def __init__(self, dim, ffn_expansion_factor, bias=False):
#         super(FeedForward, self).__init__()
#
#         hidden_features = int(dim * ffn_expansion_factor)
#
#         self.project_in = nn.Conv2d(dim, hidden_features * 2, kernel_size=1, bias=bias)
#
#         self.dwconv = nn.Conv2d(hidden_features * 2, hidden_features * 2, kernel_size=3, stride=1, padding=1,
#                                 groups=hidden_features * 2, bias=bias)
#
#         self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)
#
#     def forward(self, x):
#         x = self.project_in(x)
#         x1, x2 = self.dwconv(x).chunk(2, dim=1)
#         x = F.gelu(x1) * x2
#         x = self.project_out(x)
#         return x


##########################################################################
## Multi-DConv Head Transposed Self-Attention (MDTA)
# class Attention(nn.Module):
#     def __init__(self, dim, num_heads, bias):
#         super(Attention, self).__init__()
#         self.num_heads = num_heads
#         self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
#
#         self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=bias)
#         self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, kernel_size=3, stride=1, padding=1, groups=dim * 3, bias=bias)
#         self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
#
#     def forward(self, x):
#         b, c, h, w = x.shape
#
#         qkv = self.qkv_dwconv(self.qkv(x))
#         q, k, v = qkv.chunk(3, dim=1)
#
#         q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
#         k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
#         v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
#
#         q = torch.nn.functional.normalize(q, dim=-1)
#         k = torch.nn.functional.normalize(k, dim=-1)
#
#         attn = (q @ k.transpose(-2, -1)) * self.temperature
#         attn = attn.softmax(dim=-1)
#
#         out = (attn @ v)
#
#         out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)
#
#         out = self.project_out(out)
#         return out


##########################################################################
# class TransformerBlock(nn.Module):
#     def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type):
#         super(TransformerBlock, self).__init__()
#
#         self.norm1 = LayerNorm(dim, LayerNorm_type)
#         self.attn = Attention(dim, num_heads, bias)
#         self.norm2 = LayerNorm(dim, LayerNorm_type)
#         self.ffn = FeedForward(dim, ffn_expansion_factor, bias)
#
#     def forward(self, x):
#         x = x + self.attn(self.norm1(x))
#         x = x + self.ffn(self.norm2(x))
#
#         return x


##########################################################################
## Overlapped image patch embedding with 3x3 Conv
class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_c=3, embed_dim=48, bias=False):
        super(OverlapPatchEmbed, self).__init__()

        self.proj = nn.Conv2d(in_c, embed_dim, kernel_size=3, stride=1, padding=1, bias=bias)

    def forward(self, x):
        x = self.proj(x)

        return x


##########################################################################
## Resizing modules
class Downsample(nn.Module):
    def __init__(self, n_feat):
        super(Downsample, self).__init__()

        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat // 2, kernel_size=3, stride=1, padding=1, bias=False),
                                  nn.PixelUnshuffle(2))

    def forward(self, x):
        return self.body(x)


class Upsample(nn.Module):
    def __init__(self, n_feat):
        super(Upsample, self).__init__()

        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat * 2, kernel_size=3, stride=1, padding=1, bias=False),
                                  nn.PixelShuffle(2))

    def forward(self, x):
        return self.body(x)

# class DRRU(nn.Module):
#     def __init__(self,
#                  in_channels=96,
#                  mid_channels=96,
#                  kernel=3,
#                  stride=1,
#                  d=[1, 2, 5],
#                  bias=False):
#         super(DRRU, self).__init__()
#         self.dconv1 = nn.Conv2d(in_channels, mid_channels, kernel, stride, padding=d[0], dilation=d[0], bias=bias)
#         self.dconv2 = nn.Conv2d(mid_channels, mid_channels, kernel, stride, padding=d[1], dilation=d[1], bias=bias)
#         self.dconv5 = nn.Conv2d(mid_channels, mid_channels, kernel, stride, padding=d[2], dilation=d[2], bias=bias)
#         #self.pconv = nn.Conv2d(mid_channels, mid_channels, kernel, stride, bias=bias)
#         # self.pconv1 = nn.Conv2d(mid_channels, mid_channels, 1, stride, padding=0, groups=32, bias=bias)
#         # self.pconv3 = nn.Conv2d(mid_channels, mid_channels, 3, stride, padding=1, groups=32, bias=bias)
#         # self.pconv5 = nn.Conv2d(mid_channels, mid_channels, 5, stride, padding=2, groups=32, bias=bias)
#
#         self.pconv1 = nn.Conv2d(mid_channels, mid_channels, 1, stride, padding=0, bias=bias)
#         self.pconv3 = nn.Conv2d(mid_channels, mid_channels, 3, stride, padding=1, bias=bias)
#         self.pconv5 = nn.Conv2d(mid_channels, mid_channels, 5, stride, padding=2, bias=bias)
#
#         self.pconvo = nn.Conv2d(2*mid_channels, mid_channels, 3, stride, padding=1, bias=True)
#         self.act = nn.ReLU(inplace=True)
#
#     def forward(self, x):
#         input1 = x
#         x11 = self.pconv1(x)
#         x12 = self.pconv3(x)
#         x13 = self.pconv5(x)
#         x111 = self.dconv1(x11)
#         x122 = self.dconv2(x12)
#         x133 = self.dconv5(x13)
#         x21 = torch.cat((x111, x122), 1)
#         x21 = self.act(x21)
#         x22 = torch.cat((x122, x133), 1)
#         x22 = self.act(x22)
#         x31 = self.pconvo(x21)
#         x32 = self.pconvo(x22)
#         x41 = torch.cat((x31, x32), 1)
#         x51 = self.pconvo(self.act(x41))
#         x = x51 + input1
#         return x

# class DRN(nn.Module):
#     def __init__(self,
#                  in_channels=96,
#                  mid_channels=96,
#                  kernel=3,
#                  stride=1,
#                  d=[1, 2, 5],
#                  bias=False):
#         super(DRN, self).__init__()
#         self.dconv1 = nn.Conv2d(in_channels, mid_channels, kernel, stride, padding=d[0], dilation=d[0], bias=bias)
#         self.dconv2 = nn.Conv2d(mid_channels, mid_channels, kernel, stride, padding=d[1], dilation=d[1], bias=bias)
#         self.dconv5 = nn.Conv2d(mid_channels, mid_channels, kernel, stride, padding=d[2], dilation=d[2], bias=bias)
#         #self.pconv = nn.Conv2d(mid_channels, mid_channels, kernel, stride, bias=bias)
#         # self.pconv1 = nn.Conv2d(mid_channels, mid_channels, 1, stride, padding=0, groups=32, bias=bias)
#         # self.pconv3 = nn.Conv2d(mid_channels, mid_channels, 3, stride, padding=1, groups=32, bias=bias)
#         # self.pconv5 = nn.Conv2d(mid_channels, mid_channels, 5, stride, padding=2, groups=32, bias=bias)
#
#         self.pconv1 = nn.Conv2d(mid_channels, mid_channels, 1, stride, padding=0, bias=bias)
#         self.pconv3 = nn.Conv2d(mid_channels, mid_channels, 3, stride, padding=1, bias=bias)
#         self.pconv5 = nn.Conv2d(mid_channels, mid_channels, 5, stride, padding=2, bias=bias)
#
#         self.pconvo = nn.Conv2d(2*mid_channels, mid_channels, 3, stride, padding=1, bias=True)
#         self.act = nn.ReLU(inplace=True)
#
#         self.pa = nn.Sequential(
#             nn.Conv2d(mid_channels, 1, kernel, stride, padding=1, bias=bias),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(1, mid_channels, kernel, stride, padding=1, bias=bias),
#             nn.Sigmoid()
#         )
#
#     def forward(self, x):
#         input1 = x
#         x11 = self.pconv1(x)
#         x12 = self.pconv3(x)
#         x13 = self.pconv5(x)
#         x111 = self.dconv1(x11)
#         x122 = self.dconv2(x12)
#         x133 = self.dconv5(x13)
#         x21 = torch.cat((x111, x122), 1)
#         x21 = self.act(x21)
#         x22 = torch.cat((x122, x133), 1)
#         x22 = self.act(x22)
#         x31 = self.pconvo(x21)
#         x32 = self.pconvo(x22)
#         x41 = torch.cat((x31, x32), 1)
#         x51 = self.pconvo(self.act(x41))
#         #x = x51 + input1
#         res = self.pa(x51)
#         x = F.relu(x51 * res + input1)
#         return x

# class DRN(nn.Module):
#     def __init__(self,
#                  in_channels=96,
#                  mid_channels=96,
#                  kernel=3,
#                  stride=1,
#                  d=[1, 2, 5],
#                  bias=False):
#         super(DRN, self).__init__()
#         self.dconv1 = nn.Conv2d(in_channels, mid_channels, kernel, stride, padding=d[0], dilation=d[0], bias=bias)
#         self.dconv2 = nn.Conv2d(mid_channels, mid_channels, kernel, stride, padding=d[1], dilation=d[1], bias=bias)
#         self.dconv5 = nn.Conv2d(mid_channels, mid_channels, kernel, stride, padding=d[2], dilation=d[2], bias=bias)
#         #self.pconv = nn.Conv2d(mid_channels, mid_channels, kernel, stride, bias=bias)
#         # self.pconv1 = nn.Conv2d(mid_channels, mid_channels, 1, stride, padding=0, groups=32, bias=bias)
#         # self.pconv3 = nn.Conv2d(mid_channels, mid_channels, 3, stride, padding=1, groups=32, bias=bias)
#         # self.pconv5 = nn.Conv2d(mid_channels, mid_channels, 5, stride, padding=2, groups=32, bias=bias)
#
#         self.pconv1 = nn.Conv2d(mid_channels, mid_channels, 1, stride, padding=0, bias=bias)
#         self.pconv3 = nn.Conv2d(mid_channels, mid_channels, 3, stride, padding=1, bias=bias)
#         self.pconv5 = nn.Conv2d(mid_channels, mid_channels, 5, stride, padding=2, bias=bias)
#
#         self.pconvo = nn.Conv2d(2*mid_channels, mid_channels, 3, stride, padding=1, bias=True)
#         self.act = nn.ReLU(inplace=True)
#         #jiaru
#         self.pconvo7 = nn.Conv2d(2 * mid_channels, 32, 1, stride, padding=0, bias=True)
#         self.pconvo8 = nn.Conv2d(mid_channels, 32, 1, stride, padding=0, bias=True)
#
#         self.pa = nn.Sequential(
#             nn.Conv2d(32, 1, kernel, stride, padding=1, bias=bias),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(1, 32, kernel, stride, padding=1, bias=bias),
#             nn.Sigmoid()
#             #nn.Conv2d(96, mid_channels, kernel_size=1, bias=bias),
#             #nn.GELU()
#         )
#
#     def forward(self, x):
#         input1 = self.pconvo8(x)
#         x11 = self.pconv1(x)
#         x12 = self.pconv3(x)
#         x13 = self.pconv5(x)
#         x111 = self.dconv1(x11)
#         x122 = self.dconv2(x12)
#         x133 = self.dconv5(x13)
#         x21 = torch.cat((x111, x122), 1)
#         x21 = self.act(x21)
#         x22 = torch.cat((x122, x133), 1)
#         x22 = self.act(x22)
#         x31 = self.pconvo(x21)
#         x32 = self.pconvo(x22)
#         x41 = torch.cat((x31, x32), 1)
#         x51 = self.act(self.pconvo7(x41))
#         #x = x51 + input1
#         res = self.pa(x51)
#         x = F.relu(x51 * res + input1)
#         return x

# class GhostModule(nn.Module):
#     def __init__(self, inp, oup, kernel_size=3, ratio=2, dw_size=3, stride=1):
#         super(GhostModule, self).__init__()
#         self.oup = oup
#         init_channels = math.ceil(oup / ratio)
#         new_channels = init_channels*(ratio-1)
#
#         self.primary_conv = nn.Sequential(
#             nn.Conv2d(inp, init_channels, kernel_size, stride, kernel_size//2, bias=False),
#             nn.BatchNorm2d(init_channels),
#             nn.ReLU(inplace=True)
#         )
#
#         self.cheap_operation = nn.Sequential(
#             nn.Conv2d(init_channels, new_channels, dw_size, 1, dw_size//2, groups=init_channels, bias=False),
#             nn.BatchNorm2d(new_channels),
#             nn.ReLU(inplace=True)
#         )
#
#     def forward(self, x):
#         x1 = self.primary_conv(x)
#         x2 = self.cheap_operation(x1)
#         out = torch.cat([x1,x2], dim=1)
#         return out[:,:self.oup,:,:]


# class DRN(nn.Module):
#     def __init__(self,
#                  in_channels=96,
#                  mid_channels=96,
#                  kernel=3,
#                  stride=1,
#                  d=[1, 2, 5],
#                  bias=False):
#         super(DRN, self).__init__()
#         self.dconv1 = nn.Conv2d(in_channels, mid_channels, kernel, stride, padding=d[0], dilation=d[0], bias=bias)
#         self.dconv2 = nn.Conv2d(mid_channels, mid_channels, kernel, stride, padding=d[1], dilation=d[1], bias=bias)
#         self.dconv5 = nn.Conv2d(mid_channels, mid_channels, kernel, stride, padding=d[2], dilation=d[2], bias=bias)
#         #self.pconv = nn.Conv2d(mid_channels, mid_channels, kernel, stride, bias=bias)
#         # self.pconv1 = nn.Conv2d(mid_channels, mid_channels, 1, stride, padding=0, groups=32, bias=bias)
#         # self.pconv3333 = nn.Conv2d(mid_channels, mid_channels, 3, stride, padding=1, groups=32, bias=bias)
#         # self.pconv5555 = nn.Conv2d(mid_channels, mid_channels, 5, stride, padding=2, groups=32, bias=bias)
#         self.ghosst1 = GhostModule(96, 96, 1, 2, 3, 1)
#         self.ghosst2 = GhostModule(96, 96, 1, 2, 3, 1)
#
#         self.pconv1 = nn.Conv2d(mid_channels, mid_channels, 1, stride, padding=0, bias=bias)
#         self.pconv3 = nn.Conv2d(mid_channels, mid_channels, 3, stride, padding=1, bias=bias)
#         self.pconv5 = nn.Conv2d(mid_channels, mid_channels, 5, stride, padding=2, bias=bias)
#
#         self.pconvo = nn.Conv2d(2*mid_channels, mid_channels, 3, stride, padding=1, bias=True)
#         self.act = nn.ReLU(inplace=True)
#
#         self.pa = nn.Sequential(
#             nn.Conv2d(mid_channels, 1, kernel, stride, padding=1, bias=bias),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(1, mid_channels, kernel, stride, padding=1, bias=bias),
#             nn.Sigmoid()
#         )
#
#     def forward(self, x):
#         input1 = x
#         x11 = self.pconv1(x)
#         x12 = self.pconv3(x)
#         x13 = self.pconv5(x)
#         x111 = self.dconv1(x11)
#         x122 = self.dconv2(x12)
#         x133 = self.dconv5(x13)
#         x21 = torch.cat((x111, x122), 1)
#         x21 = self.act(x21)
#         x22 = torch.cat((x122, x133), 1)
#         x22 = self.act(x22)
#         x31 = self.pconvo(x21)
#         x32 = self.pconvo(x22)
#         x41 = torch.cat((x31, x32), 1)
#         x51 = self.pconvo(self.act(x41))
#         # x511 = self.pconv3333(x51)
#         # x512 = self.pconv5555(x51)
#
#         x511 = self.ghosst1(x51)
#         x512 = self.ghosst2(x51)
#         x61 = x512 + x511
#         #x = x51 + input1
#         res = self.pa(x61)
#         #x = F.relu(x51 * res + input1)
#         x = x51 * res
#         return x

class DRRU(nn.Module):
    def __init__(self,
                 in_channels=96,
                 mid_channels=96,
                 kernel=3,
                 stride=1,
                 d=[1, 2, 5],
                 bias=False):
        super(DRRU, self).__init__()
        self.dconv1 = nn.Conv2d(in_channels, mid_channels, kernel, stride, padding=d[0], dilation=d[0], bias=bias)
        self.dconv2 = nn.Conv2d(mid_channels, mid_channels, kernel, stride, padding=d[1], dilation=d[1], bias=bias)
        self.dconv5 = nn.Conv2d(mid_channels, mid_channels, kernel, stride, padding=d[2], dilation=d[2], bias=bias)
        #self.pconv = nn.Conv2d(mid_channels, mid_channels, kernel, stride, bias=bias)
        # self.pconv1 = nn.Conv2d(mid_channels, mid_channels, 1, stride, padding=0, groups=32, bias=bias)
        # self.pconv3 = nn.Conv2d(mid_channels, mid_channels, 3, stride, padding=1, groups=32, bias=bias)
        # self.pconv5 = nn.Conv2d(mid_channels, mid_channels, 5, stride, padding=2, groups=32, bias=bias)
        # self.paa2 = nn.Sequential(
        #     nn.Conv2d(mid_channels, mid_channels, 7, stride, padding=3, bias=bias),
        #     nn.Sigmoid()
        # )

        self.pconv1 = nn.Conv2d(mid_channels, mid_channels, 1, stride, padding=0, bias=bias)
        self.pconv3 = nn.Conv2d(mid_channels, mid_channels, 3, stride, padding=1, bias=bias)
        self.pconv5 = nn.Conv2d(mid_channels, mid_channels, 5, stride, padding=2, bias=bias)

        self.pconvo = nn.Conv2d(2*mid_channels, mid_channels, 3, stride, padding=1, bias=True)
        self.act = nn.ReLU(inplace=True)

        #maxpoool = nn.AdaptiveMaxPool2d((1, 1))
        self.siggm =  nn.Sigmoid()
        self.sppconv = nn.Conv2d(2, 1, 7, stride, padding=3, bias=bias)

        self.pa = nn.Sequential(
            nn.Conv2d(mid_channels, 1, 1, stride, padding=0, bias=bias),
            nn.ReLU(inplace=True),
            #nn.Conv2d(1, mid_channels, kernel, stride, padding=1, bias=bias),
            nn.Conv2d(1, mid_channels, 1, stride, padding=0, bias=bias),
            nn.Sigmoid()
        )

    def forward(self, x):
        #input1 = x
        x11 = self.pconv1(x)
        x12 = self.pconv3(x)
        x13 = self.pconv5(x)
        x111 = self.dconv1(x11)
        x122 = self.dconv2(x12)
        x133 = self.dconv5(x13)
        x21 = torch.cat((x111, x122), 1)
        x21 = self.act(x21)
        x22 = torch.cat((x122, x133), 1)
        x22 = self.act(x22)
        x31 = self.pconvo(x21)
        x32 = self.pconvo(x22)
        x41 = torch.cat((x31, x32), 1)
        x51 = self.pconvo(self.act(x41))
        #x = x51 + input1
        res = self.pa(x51)
        #jiaru
        #res2 = self.paa2(x51)
        #x = F.relu(x51 * res + input1)
        #x = x51 * res

        avgpoool = torch.mean(x51, dim=1, keepdim=True)
        maxpoool, _ = torch.max(x51, dim=1, keepdim=True)

        # xa1 = avgpoool(x51)
        # xm1 = maxpoool(x51)
        xh1 = torch.cat((avgpoool, maxpoool), 1)
        xh2 = self.sppconv(xh1)
        xh2 = self.siggm(xh2)
        #jiaru
        #x = x51 * res
        #jiaru
        x = x51 * res + x51 * xh2
        return x


# class DRRU(nn.Module):
#     def __init__(self,
#                  in_channels=96,
#                  mid_channels=96,
#                  kernel=3,
#                  stride=1,
#                  d=[1, 2, 5],
#                  bias=False):
#         super(DRRU, self).__init__()
#         self.dconv1 = nn.Conv2d(in_channels, mid_channels, kernel, stride, padding=d[0], dilation=d[0], bias=bias)
#         self.dconv2 = nn.Conv2d(mid_channels, mid_channels, kernel, stride, padding=d[1], dilation=d[1], bias=bias)
#         self.dconv5 = nn.Conv2d(mid_channels, mid_channels, kernel, stride, padding=d[2], dilation=d[2], bias=bias)
#         #self.pconv = nn.Conv2d(mid_channels, mid_channels, kernel, stride, bias=bias)
#         # self.pconv1 = nn.Conv2d(mid_channels, mid_channels, 1, stride, padding=0, groups=32, bias=bias)
#         # self.pconv3 = nn.Conv2d(mid_channels, mid_channels, 3, stride, padding=1, groups=32, bias=bias)
#         # self.pconv5 = nn.Conv2d(mid_channels, mid_channels, 5, stride, padding=2, groups=32, bias=bias)
#         # self.paa2 = nn.Sequential(
#         #     nn.Conv2d(mid_channels, mid_channels, 7, stride, padding=3, bias=bias),
#         #     nn.Sigmoid()
#         # )
#
#         self.pconv1 = nn.Conv2d(mid_channels, mid_channels, 1, stride, padding=0, bias=bias)
#         self.pconv3 = nn.Conv2d(mid_channels, mid_channels, 3, stride, padding=1, bias=bias)
#         self.pconv5 = nn.Conv2d(mid_channels, mid_channels, 5, stride, padding=2, bias=bias)
#
#         self.ghosst = GhostModule(192, 96, 3, 2, 3, 1)
#         #self.pconvo = nn.Conv2d(2*mid_channels, mid_channels, 3, stride, padding=1, bias=True)
#         self.act = nn.ReLU(inplace=True)
#
#         #maxpoool = nn.AdaptiveMaxPool2d((1, 1))
#         self.siggm =  nn.Sigmoid()
#         self.sppconv = nn.Conv2d(2, 1, 7, stride, padding=3, bias=bias)
#
#         self.pa = nn.Sequential(
#             nn.Conv2d(mid_channels, 1, 1, stride, padding=0, bias=bias),
#             nn.ReLU(inplace=True),
#             #nn.Conv2d(1, mid_channels, kernel, stride, padding=1, bias=bias),
#             nn.Conv2d(1, mid_channels, 1, stride, padding=0, bias=bias),
#             nn.Sigmoid()
#         )
#
#     def forward(self, x):
#         #input1 = x
#         x11 = self.pconv1(x)
#         x12 = self.pconv3(x)
#         x13 = self.pconv5(x)
#         x111 = self.dconv1(x11)
#         x122 = self.dconv2(x12)
#         x133 = self.dconv5(x13)
#         x21 = torch.cat((x111, x122), 1)
#         x21 = self.act(x21)
#         x22 = torch.cat((x122, x133), 1)
#         x22 = self.act(x22)
#         x31 = self.ghosst(x21)
#         x32 = self.ghosst(x22)
#         x41 = torch.cat((x31, x32), 1)
#         x51 = self.ghosst(self.act(x41))
#         #x = x51 + input1
#         res = self.pa(x51)
#         #jiaru
#         #res2 = self.paa2(x51)
#         #x = F.relu(x51 * res + input1)
#         #x = x51 * res
#
#         avgpoool = torch.mean(x51, dim=1, keepdim=True)
#         maxpoool, _ = torch.max(x51, dim=1, keepdim=True)
#
#         # xa1 = avgpoool(x51)
#         # xm1 = maxpoool(x51)
#         xh1 = torch.cat((avgpoool, maxpoool), 1)
#         xh2 = self.sppconv(xh1)
#         xh2 = self.siggm(xh2)
#         #jiaru
#         #x = x51 * res
#         #jiaru
#         x = x51 * res + x51 * xh2
#         return x

# class DRRU(nn.Module):
#     def __init__(self,
#                  in_channels=96,
#                  mid_channels=96,
#                  kernel=3,
#                  stride=1,
#                  d=[1, 2, 5],
#                  bias=False):
#         super(DRRU, self).__init__()
#         self.dconv1 = nn.Conv2d(in_channels, mid_channels, kernel, stride, padding=d[0], dilation=d[0], bias=bias)
#         self.dconv2 = nn.Conv2d(mid_channels, mid_channels, kernel, stride, padding=d[1], dilation=d[1], bias=bias)
#         self.dconv5 = nn.Conv2d(mid_channels, mid_channels, kernel, stride, padding=d[2], dilation=d[2], bias=bias)
#         #self.pconv = nn.Conv2d(mid_channels, mid_channels, kernel, stride, bias=bias)
#         # self.pconv1 = nn.Conv2d(mid_channels, mid_channels, 1, stride, padding=0, groups=32, bias=bias)
#         # self.pconv3 = nn.Conv2d(mid_channels, mid_channels, 3, stride, padding=1, groups=32, bias=bias)
#         # self.pconv5 = nn.Conv2d(mid_channels, mid_channels, 5, stride, padding=2, groups=32, bias=bias)
#
#         self.pconv1 = nn.Conv2d(mid_channels, mid_channels, 1, stride, padding=0, bias=bias)
#         self.pconv3 = nn.Conv2d(mid_channels, mid_channels, 3, stride, padding=1, bias=bias)
#         self.pconv5 = nn.Conv2d(mid_channels, mid_channels, 5, stride, padding=2, bias=bias)
#
#         self.pconvo = nn.Conv2d(2*mid_channels, mid_channels, 3, stride, padding=1, bias=True)
#         self.act = nn.ReLU(inplace=True)
#
#         #self.cconvoo1 = nn.Conv2d(mid_channels, 1, kernel, stride, padding=1, bias=bias)
#         #self.cconvoo2 = nn.Conv2d(mid_channels, 1, 1, stride, padding=0, bias=bias)
#
#         self.pa = nn.Sequential(
#             #nn.Conv2d(mid_channels, 1, kernel, stride, padding=1, bias=bias),
#             nn.ReLU(inplace=True),
#             #nn.Conv2d(1, mid_channels, kernel, stride, padding=1, bias=bias),
#             nn.Conv2d(1, mid_channels, 1, stride, padding=0, bias=bias),
#             nn.Sigmoid()
#         )
#
#     def forward(self, x):
#         #input1 = x
#         x11 = self.pconv1(x)
#         x12 = self.pconv3(x)
#         x13 = self.pconv5(x)
#         x111 = self.dconv1(x11)
#         x122 = self.dconv2(x12)
#         x133 = self.dconv5(x13)
#         x21 = torch.cat((x111, x122), 1)
#         x21 = self.act(x21)
#         x22 = torch.cat((x122, x133), 1)
#         x22 = self.act(x22)
#         x31 = self.pconvo(x21)
#         x32 = self.pconvo(x22)
#         x41 = torch.cat((x31, x32), 1)
#         x51 = self.pconvo(self.act(x41))
#         #x777 = self.cconvoo1(x51)
#         #x888 = self.cconvoo2(x51)
#         #x78 = x777 +x888
#
#         #x = x51 + input1
#         res = self.pa(x51)
#         #x = F.relu(x51 * res + input1)
#         x = x51 * res
#         return x

##########################################################################
##RTLormer(Refined Transformer-like)
class SCANet(nn.Module):
    def __init__(self,
                 inp_channels=3,
                 out_channels=3,
                 dim=48,
                 num_blocks=[4, 6, 6, 8],
                 ffn_expansion_factor=2,
                 bias=False,
                 dialtion_drn=[1, 2, 5],

                 # heads=[1, 2, 4, 8],
                 ):

        super(SCANet, self).__init__()

        self.patch_embed = OverlapPatchEmbed(inp_channels, dim)

        self.encoder_level1 = nn.Sequential(*[
            TransformerBlock(dim=dim, #num_heads=heads[0],
                             ffn_expansion_factor=ffn_expansion_factor, bias=bias,
                             ) for i in range(num_blocks[0])])

        self.down1_2 = Downsample(dim)  ## From Level 1 to Level 2
        self.encoder_level2 = nn.Sequential(*[
            TransformerBlock(dim=int(dim * 2 ** 1), #num_heads=heads[1],
                             ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias) for i in range(num_blocks[1])])

        self.down2_3 = Downsample(int(dim * 2 ** 1))  ## From Level 2 to Level 3
        self.encoder_level3 = nn.Sequential(*[
            TransformerBlock(dim=int(dim * 2 ** 2), #num_heads=heads[2],
                             ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias) for i in range(num_blocks[2])])

        self.down3_4 = Downsample(int(dim * 2 ** 2))  ## From Level 3 to Level 4
        self.latent = nn.Sequential(*[
            TransformerBlock(dim=int(dim * 2 ** 3), #num_heads=heads[3],
                             ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias) for i in range(num_blocks[3])])

        self.up4_3 = Upsample(int(dim * 2 ** 3))  ## From Level 4 to Level 3
        self.reduce_chan_level3 = nn.Conv2d(int(dim * 2 ** 3), int(dim * 2 ** 2), kernel_size=1, bias=bias)
        self.decoder_level3 = nn.Sequential(*[
            TransformerBlock(dim=int(dim * 2 ** 2), #num_heads=heads[2],
                             ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias) for i in range(num_blocks[2])])

        self.up3_2 = Upsample(int(dim * 2 ** 2))  ## From Level 3 to Level 2
        self.reduce_chan_level2 = nn.Conv2d(int(dim * 2 ** 2), int(dim * 2 ** 1), kernel_size=1, bias=bias)
        self.decoder_level2 = nn.Sequential(*[
            TransformerBlock(dim=int(dim * 2 ** 1), #num_heads=heads[1],
                             ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias) for i in range(num_blocks[1])])

        self.up2_1 = Upsample(int(dim * 2 ** 1))  ## From Level 2 to Level 1  (NO 1x1 conv to reduce channels)

        self.decoder_level1 = nn.Sequential(*[
            TransformerBlock(dim=int(dim * 2 ** 1), #num_heads=heads[0],
                             ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias) for i in range(num_blocks[0])])

        # self.refinement = nn.Sequential(*[
        #     TransformerBlock(dim=int(dim * 2 ** 1), #num_heads=heads[0],
        #                      ffn_expansion_factor=ffn_expansion_factor,
        #                      bias=bias) for i in range(num_refinement_blocks)])



        self.drn1 = DRRU(96, 96, 3, 1, dialtion_drn, bias)
        self.drn2 = DRRU(96, 96, 3, 1, dialtion_drn, bias)
        self.drn3 = DRRU(96, 96, 3, 1, dialtion_drn, bias)

        self.output = nn.Conv2d(int(dim * 2 ** 1), out_channels, kernel_size=3, stride=1, padding=1, bias=bias)
        #加入
        #self.output11 = nn.Conv2d(32, out_channels, kernel_size=3, stride=1, padding=1, bias=bias)

        self.catconv3 = nn.Conv2d(192, 192, 3, 1, padding=1, groups=192, bias=bias)
        self.catconv2 = nn.Conv2d(96, 96, 3, 1, padding=1, groups=96, bias=bias)
        self.catconv1 = nn.Conv2d(48, 48, 3, 1, padding=1, groups=48, bias=bias)
        #self.catconv0 = nn.Conv2d(mid_channels, 1, 1, stride, padding=0, bias=bias)
        #self.actcat = nn.GELU()
        self.cats = nn.Sigmoid()

        #jiaru
        self.conv_i = nn.Sequential(
            nn.Conv2d(96 + 96, 96, 3, 1, 1, bias=False),
            nn.Sigmoid()
        )
        self.conv_f = nn.Sequential(
            nn.Conv2d(96 + 96, 96, 3, 1, 1, bias=False),
            nn.Sigmoid()
        )
        self.conv_g = nn.Sequential(
            nn.Conv2d(96 + 96, 96, 3, 1, 1, bias=False),
            nn.Tanh()
        )
        self.conv_o = nn.Sequential(
            nn.Conv2d(96 + 96, 96, 3, 1, 1, bias=False),
            nn.Sigmoid()
        )
        # self.res_conv1 = nn.Sequential(
        #     nn.Conv2d(96, 96, 3, 1, 1, bias=False),
        #     nn.ReLU(),
        #     nn.Conv2d(96, 96, 3, 1, 1, bias=False),
        #     nn.ReLU()
        # )


    def forward(self, inp_img):

        inp_enc_level1 = self.patch_embed(inp_img)
        out_enc_level1 = self.encoder_level1(inp_enc_level1)

        inp_enc_level2 = self.down1_2(out_enc_level1)
        out_enc_level2 = self.encoder_level2(inp_enc_level2)

        inp_enc_level3 = self.down2_3(out_enc_level2)
        out_enc_level3 = self.encoder_level3(inp_enc_level3)

        inp_enc_level4 = self.down3_4(out_enc_level3)
        latent = self.latent(inp_enc_level4)


        inp_dec_level3 = self.up4_3(latent)
        #加入
        out_enc_level31 = self.catconv3(out_enc_level3)
        out_enc_level31 = self.cats(out_enc_level31)
        out_enc_level3 = out_enc_level3 * out_enc_level31
        out_enc_level3 = out_enc_level3 * out_enc_level31 + out_enc_level3

        inp_dec_level3 = torch.cat([inp_dec_level3, out_enc_level3], 1)
        inp_dec_level3 = self.reduce_chan_level3(inp_dec_level3)
        out_dec_level3 = self.decoder_level3(inp_dec_level3)



        inp_dec_level2 = self.up3_2(out_dec_level3)
        #jiaru
        out_enc_level21 = self.catconv2(out_enc_level2)
        out_enc_level21 = self.cats(out_enc_level21)
        out_enc_level2 = out_enc_level2 * out_enc_level21
        out_enc_level2 = out_enc_level2 * out_enc_level21 + out_enc_level2

        inp_dec_level2 = torch.cat([inp_dec_level2, out_enc_level2], 1)
        inp_dec_level2 = self.reduce_chan_level2(inp_dec_level2)
        out_dec_level2 = self.decoder_level2(inp_dec_level2)




        inp_dec_level1 = self.up2_1(out_dec_level2)
        #加入
        out_enc_level11 = self.catconv1(out_enc_level1)
        out_enc_level11 = self.cats(out_enc_level11)
        out_enc_level1 = out_enc_level1 * out_enc_level11
        out_enc_level1 = out_enc_level1 * out_enc_level11 + out_enc_level1

        inp_dec_level1 = torch.cat([inp_dec_level1, out_enc_level1], 1)
        out_dec_level1 = self.decoder_level1(inp_dec_level1)

        #out_dec_level1 = self.refinement(out_dec_level1)


        # out_dec_level1 = self.drn1(out_dec_level1)
        # out_dec_level1 = self.drn2(out_dec_level1)
        # out_dec_level1 = self.drn3(out_dec_level1)

        #jiaru
        batch_size, row, col = out_dec_level1.size(0), out_dec_level1.size(2), out_dec_level1.size(3)
        #batch_size, row, col = 1, 128, 128
        h = out_dec_level1.new_zeros(batch_size, 96, row, col)
        c = out_dec_level1.new_zeros(batch_size, 96, row, col)

        for i in range(1):
            #x = torch.cat((input, x), 1)
            #x = self.inconv1(x)  # 这里比较关键，上一行有没有会决定inconv1的设定的输入通道数是3还是6
            #x = x + input1
            xa = out_dec_level1
            x = torch.cat((out_dec_level1, h), 1)
            i = self.conv_i(x)
            f = self.conv_f(x)
            g = self.conv_g(x)
            o = self.conv_o(x)
            c = f * c + i * g
            h = o * torch.tanh(c)

            out_dec_level1 = h

            #resx = x
            x1 = self.drn1(out_dec_level1)
            x2 = self.drn2(F.relu(out_dec_level1 + x1))
            x3 = self.drn3(F.relu(out_dec_level1 + x1 + x2))
            out_dec_level1 = F.relu(out_dec_level1 + x1 + x2 + x3)


            #x = self.outconv1(x)
            out_dec_level1 = out_dec_level1 + xa

        #jiaru
        # x1 = self.drn1(out_dec_level1)
        # x2 = self.drn2(F.relu(out_dec_level1 + x1))
        # x3 = self.drn3(F.relu(out_dec_level1 + x1 + x2))
        # out_dec_level1 = F.relu(out_dec_level1 + x1 + x2 + x3)

        #### For Dual-Pixel Defocus Deblurring Task ####
        # if self.dual_pixel_task:
        #     out_dec_level1 = out_dec_level1 + self.skip_conv(inp_enc_level1)
        #     out_dec_level1 = self.output(out_dec_level1)
        ###########################
        #else:
        out_dec_level1 = self.output(out_dec_level1) + inp_img
        #加入
        #out_dec_level1 = self.output11(out_dec_level1) + inp_img

        return out_dec_level1
