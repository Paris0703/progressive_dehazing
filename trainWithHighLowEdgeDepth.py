
#按照论文包含深度

import torch
from torch.utils.data import DataLoader

from data_loader import *
from tqdm import tqdm

from submitDehazeNet import DehazeNet
from  dehazeformer2 import DehazeFormer
import random


torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = True

device = torch.device("cuda:0" if (torch.cuda.is_available()) else "cpu")
Allepoch = 390
currentEpoch = 0
init_lr=0.0001 *(1-currentEpoch/Allepoch)
print(init_lr)








# dehazeNet = DehazeFormer(
#         embed_dims=[24, 48, 96, 48, 24],
#         mlp_ratios=[2., 4., 4., 2., 2.],
#         depths=[4, 4, 4, 2, 2],
#         num_heads=[2, 4, 6, 1, 1],
#         attn_ratio=[0, 1 / 2, 1, 0, 0],
#         conv_type=['DWConv', 'DWConv', 'DWConv', 'DWConv', 'DWConv']).to(device)#DehazeNet().to(device)

dehazeNet  = DehazeFormer(
                 embed_dims=[24, 48, 96, 192, 384, 192, 96, 48, 24],
                 mlp_ratios=[2., 2., 2., 4., 4., 2., 2., 2., 2.],
                 depths=[8, 8, 16, 16, 16, 8, 8, 8, 8],
                 num_heads=[2, 2, 4, 4, 6, 1, 1, 1, 1],
                 attn_ratio=[1 / 4, 1 / 4, 1 / 4, 1 / 2, 3 / 4, 0, 0, 0, 0],
                 conv_type=['DWConv', 'DWConv', 'DWConv', 'DWConv', 'DWConv', 'DWConv', 'DWConv', 'DWConv', 'DWConv', ],
                 ).cuda()

batch_size = 4
num_workers = 4



for name, param in dehazeNet.named_parameters():

    if param.grad is not None and torch.isnan(param.grad).any():
        print(f"NaN detected in gradient of {name}")

optimizer = torch.optim.AdamW(dehazeNet.parameters(), lr =init_lr, betas=(0.9, 0.999),eps=1e-08)#torch.optim.SGD(dehazeNet.parameters(), lr=init_lr)#
dataloader = DataLoader(PairLoader(model="train",depth=True,length=(Allepoch-currentEpoch)*1000*batch_size),batch_size=batch_size, shuffle=False, num_workers=num_workers,pin_memory=True,drop_last=True)


criterions  = [nn.MSELoss()]#[nn.MSELoss(),perceptualLoss()]


if __name__ == "__main__":
    loop = tqdm(enumerate(dataloader), total=len(dataloader))

    epoch = 0
    LossDehaze = 0
    LossPerceptual = 0

    LossDehazeReside = 0
    LossPerceptualReside = 0

    # torch.autograd.set_detect_anomaly(True)

    for name, param in dehazeNet.named_parameters():
        print(f"{name}: {optimizer.param_groups[0]['lr']}")
        break
    for i, batch in loop:
        with torch.no_grad():
            clearimage = batch['clear_img'].to(device).detach()
            hazeimage = batch['haze_img'].to(device).detach()



        optimizer.zero_grad()


        fakeClear = dehazeNet(hazeimage)




        lossdehaze = criterions[0](fakeClear,clearimage)

        # if fakeClear.isnan().any():
        #     # for name, param in dehazeNet.named_parameters():
        #     #     if param.grad is not None and torch.isnan(param.grad).any():
        #     #         print(f"BAD {name}")
        #     #     else:
        #     #         print(f"OK {name}")
        #     # lossdehaze.backward()
        #     # optimizer.step()
        #     # for name, param in dehazeNet.named_parameters():
        #     #     if param.grad is not None and torch.isnan(param.grad).any():
        #     #         print(f"BAD {name}")
        #     #     else:
        #     #         print(f"OK {name}")
        #     break
        # with torch.autograd.detect_anomaly():
        lossdehaze.backward()
        optimizer.step()

        LossDehaze =  LossDehaze + lossdehaze.detach()



        loop.set_description(f'[{currentEpoch}/{Allepoch}]')
        loop.set_postfix(LossDehaze = LossDehaze*2,LossDehazeReside = LossDehazeReside,mLossPerceptual = LossPerceptual)


        if (i % 1000 == 0):

            lr = 0.0001 *(1-currentEpoch/Allepoch)

            for param_group in optimizer.param_groups:
                param_group["lr"] = lr

            currentEpoch = currentEpoch + 1

            for name, param in dehazeNet.named_parameters():
                print(f"{name}: {optimizer.param_groups[0]['lr']}")
                break



            torch.save(dehazeNet.state_dict(), r'C:\Users\Admin\Desktop\paper4\perp4codeNHhaze\weight\\' + str(currentEpoch) + "_" + str(LossDehaze+LossDehazeReside)[7:15]+ "_" + str(LossPerceptual)[7:15]+ "_" + '.pth')
            # if currentEpoch >= Allepoch:
            #     break
            LossDehaze = 0
            LossDehazeReside = 0
            LossPerceptual = 0

