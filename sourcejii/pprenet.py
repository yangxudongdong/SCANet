import torch
import torch.nn as nn
import torch.nn.functional as F
from thop import profile
from torch.autograd import Variable
device = torch.device("cuda:0")

# class PReNet(nn.Module):
#     def __init__(self, recurrent_iter=6):
#         super(PReNet, self).__init__()
#         self.iteration = recurrent_iter
#         self.conv0 = nn.Sequential(
#             nn.Conv2d(6, 32, 3, 1, 1),
#             nn.ReLU()
#         )
#         self.res_conv1 = nn.Sequential(
#             nn.Conv2d(32, 32, 3, 1, 1),
#             nn.ReLU(),
#             nn.Conv2d(32, 32, 3, 1, 1),
#             nn.ReLU()
#         )
#         self.res_conv2 = nn.Sequential(
#             nn.Conv2d(32, 32, 3, 1, 1),
#             nn.ReLU(),
#             nn.Conv2d(32, 32, 3, 1, 1),
#             nn.ReLU()
#         )
#         self.res_conv3 = nn.Sequential(
#             nn.Conv2d(32, 32, 3, 1, 1),
#             nn.ReLU(),
#             nn.Conv2d(32, 32, 3, 1, 1),
#             nn.ReLU()
#         )
#         self.res_conv4 = nn.Sequential(
#             nn.Conv2d(32, 32, 3, 1, 1),
#             nn.ReLU(),
#             nn.Conv2d(32, 32, 3, 1, 1),
#             nn.ReLU()
#         )
#         self.res_conv5 = nn.Sequential(
#             nn.Conv2d(32, 32, 3, 1, 1),
#             nn.ReLU(),
#             nn.Conv2d(32, 32, 3, 1, 1),
#             nn.ReLU()
#         )
#         self.conv_i = nn.Sequential(
#             nn.Conv2d(32 + 32, 32, 3, 1, 1),
#             nn.Sigmoid()
#         )
#         self.conv_f = nn.Sequential(
#             nn.Conv2d(32 + 32, 32, 3, 1, 1),
#             nn.Sigmoid()
#         )
#         self.conv_g = nn.Sequential(
#             nn.Conv2d(32 + 32, 32, 3, 1, 1),
#             nn.Tanh()
#         )
#         self.conv_o = nn.Sequential(
#             nn.Conv2d(32 + 32, 32, 3, 1, 1),
#             nn.Sigmoid()
#         )
#         self.conv = nn.Sequential(
#             nn.Conv2d(32, 3, 3, 1, 1),
#         )
#
#     def forward(self, input):
#         batch_size, row, col = input.size(0), input.size(2), input.size(3)
#
#         x = input
#         h = Variable(torch.zeros(batch_size, 32, row, col))
#         c = Variable(torch.zeros(batch_size, 32, row, col))
#
#         h = h.to(device)
#         c = c.to(device)
#
#         for i in range(self.iteration):
#             x = torch.cat((input, x), 1)
#             x = self.conv0(x)
#
#             x = torch.cat((x, h), 1)
#             i = self.conv_i(x)
#             f = self.conv_f(x)
#             g = self.conv_g(x)
#             o = self.conv_o(x)
#             c = f * c + i * g
#             h = o * torch.tanh(c)
#
#             x = h
#             resx = x
#             x = F.relu(self.res_conv1(x) + resx)
#             resx = x
#             x = F.relu(self.res_conv2(x) + resx)
#             resx = x
#             x = F.relu(self.res_conv3(x) + resx)
#             resx = x
#             x = F.relu(self.res_conv4(x) + resx)
#             resx = x
#             x = F.relu(self.res_conv5(x) + resx)
#             x = self.conv(x)
#
#             x = x + input
#
#         return x


class PReNet(nn.Module):
#class PRN(nn.Module):
    def __init__(self, recurrent_iter=6):
        super(PReNet, self).__init__()
        self.iteration = recurrent_iter

        self.conv0 = nn.Sequential(
            nn.Conv2d(6, 32, 3, 1, 1),
            nn.ReLU()
        )
        self.res_conv1 = nn.Sequential(
            nn.Conv2d(32, 32, 3, 1, 1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, 1, 1),
            nn.ReLU()
        )
        self.res_conv2 = nn.Sequential(
            nn.Conv2d(32, 32, 3, 1, 1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, 1, 1),
            nn.ReLU()
        )
        self.res_conv3 = nn.Sequential(
            nn.Conv2d(32, 32, 3, 1, 1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, 1, 1),
            nn.ReLU()
        )
        self.res_conv4 = nn.Sequential(
            nn.Conv2d(32, 32, 3, 1, 1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, 1, 1),
            nn.ReLU()
        )
        self.res_conv5 = nn.Sequential(
            nn.Conv2d(32, 32, 3, 1, 1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, 1, 1),
            nn.ReLU()
        )
        self.conv = nn.Sequential(
            nn.Conv2d(32, 3, 3, 1, 1),
        )

    def forward(self, input):

        x = input

        for i in range(self.iteration):
            x = torch.cat((input, x), 1)
            x = self.conv0(x)
            resx = x
            x = F.relu(self.res_conv1(x) + resx)
            resx = x
            x = F.relu(self.res_conv2(x) + resx)
            resx = x
            x = F.relu(self.res_conv3(x) + resx)
            resx = x
            x = F.relu(self.res_conv4(x) + resx)
            resx = x
            x = F.relu(self.res_conv5(x) + resx)
            x = self.conv(x)

            x = x + input

        return x