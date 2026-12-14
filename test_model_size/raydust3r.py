from dust3r.ray_model import AsymmetricCroCo3DRayStereo
from math import inf

model = AsymmetricCroCo3DRayStereo(
    pos_embed="G-Ray+RayRoPE",
    patch_embed_cls="ManyAR_PatchEmbed",
    img_size=(512, 512),
    head_type="dpt",
    output_mode="pts3d",
    depth_mode=("exp", -inf, inf),
    conf_mode=("exp", 1, inf),
    enc_embed_dim=1024,
    enc_depth=24,
    enc_num_heads=16,
    dec_embed_dim=768,
    dec_depth=12,
    dec_num_heads=12,
)

total_params = sum(p.numel() for p in model.parameters())

trainable_params = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

model_bytes = sum(
    p.numel() * p.element_size()
    for p in model.parameters()
)

print(f"Total parameters:     {total_params:,}")
print(f"Trainable parameters: {trainable_params:,}")
print(f"Model size (GB):      {model_bytes / 10**9:.4f}")
print(f"Model size (GiB):     {model_bytes / 2**30:.4f}")

print("\nParameter breakdown:")

for name, module in model.named_children():
    count = sum(p.numel() for p in module.parameters())
    print(f"{name:30s} {count:15,}")