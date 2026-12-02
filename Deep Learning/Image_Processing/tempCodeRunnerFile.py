f.dtype) - 0.5) * tau
    j = torch.searchsorted(s, pts, right=True).clamp(max=w - 1)   # bin of each sample (Eq. 4)
    remove = torch.zeros(w, dtype=torch.bool, device=f.device)
    remove[j] = True