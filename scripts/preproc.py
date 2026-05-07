import torch
def convert_p4top5(i):
    paradigm = [0,1,2,5,7,8]
    pt = torch.load(f"data/processed4/{i}.pt")
    pt['DATA'] = pt['DATA'][:,:,paradigm]
    torch.save(pt, f"data/processed5/{i}.pt")
