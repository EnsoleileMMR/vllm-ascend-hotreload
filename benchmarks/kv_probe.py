import torch, torch_npu
torch.npu.set_device(0)
for dtype in [torch.float8_e4m3fn,torch.float32]:
    try:
        x=torch.linspace(-6.,6.,64*128*8*128,device="npu").bfloat16().view(64,128,8,128)
        packed=x.to(dtype)
        y=packed.bfloat16()
        print(dtype,packed.element_size(),(x-y).abs().max().item(),flush=True)
        out=torch.empty((64,2,128,8,128),device="npu",dtype=dtype)
        out[:,0].copy_(packed)
        print(torch.equal(out[:,0].bfloat16(),y),flush=True)
    except Exception as e:print(type(e),str(e)[:320],flush=True)
