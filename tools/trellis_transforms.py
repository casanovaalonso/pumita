"""Shared transforms for the historical Qwen calibration tools."""
import torch


def unrotate(x):
    r,n = x.shape
    for k in (1,2,4,8,16,32):
        a,b = x.reshape(-1,2,k).unbind(1)
        x = torch.stack((a+b,a-b),1)
    j = torch.arange(1,n+1,device=x.device,dtype=torch.long)
    s = 1.-2.*((((j*2654435761)^(j*j*2246822519))>>31)&1).float()
    return x.view(r,-1,64).transpose(1,2).reshape(r,n)*s*.125


def apply_gain(data,gain):
    d = data.reshape(len(gain),-1,18).copy()
    s = d[:,:,:2].copy().view('<f2').astype('f4')
    d[:,:,:2] = (s*gain[:,None,None]).astype('<f2').view('u1')
    return d.reshape(data.shape)
