import torch
import torch.nn as nn
from .layers import DoubleConv,DownSample,UpSample

class UNet(nn.Module):
    def __init__(self,in_channels,base_channels,out_channels):
        super(UNet,self).__init__()
        self.enc1 = DoubleConv(in_channels,base_channels)
        self.enc2 = DownSample(base_channels,base_channels*2)
        self.enc3 = DownSample(base_channels*2,base_channels*4)
        self.enc4 = DownSample(base_channels*4,base_channels*8)

        self.mid = DoubleConv(base_channels*8,base_channels*16)

        self.dec4 = UpSample(base_channels*16,base_channels*8)
        self.dec3 = UpSample(base_channels*8,base_channels*4)
        self.dec2 = UpSample(base_channels*4,base_channels*2)
        self.dec1 = UpSample(base_channels*2,base_channels)

        self.out = nn.Conv2d(base_channels,out_channels,kernel_size=1)

    def forward(self,x):
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)

        b = self.mid(e4)

        d4 = self.dec4(b,e4)
        d3 = self.dec3(d4,e3)
        d2 = self.dec2(d3,e2)
        d1 = self.dec1(d2,e1)

        out = self.out(d1)
        return out
