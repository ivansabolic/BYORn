import torch
from PIL import Image

# Generate random values for RGB (3 channels, 16x16)
image_tensor = torch.randn(3, 16, 16)

# Normalize the entire tensor to [0, 255]
min_val = image_tensor.min()
max_val = image_tensor.max()
image_tensor = 255 * (image_tensor - min_val) / (max_val - min_val)

# Convert to uint8 and rearrange dimensions for PIL (C, H, W) → (H, W, C)
image_tensor = image_tensor.byte()
image_array = image_tensor.permute(1, 2, 0).numpy()

# Save as PNG
image = Image.fromarray(image_array)
image.save('rand_gaussian_trigger.png')

