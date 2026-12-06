"""Template: place GSC in front of an existing PyTorch classifier."""
import torch.nn as nn

from gsc import GSCImagePurifier

# Assume `train_loader` yields clean image batches and `classifier` is a trained model.
#
# purifier = GSCImagePurifier(
#     patch_size=2,
#     epsilon=2/255,
#     rho=0.20,
#     initial_clusters=32,
#     max_clusters=256,
# ).fit_loader(train_loader, max_patches=100_000)
#
# defended_model = nn.Sequential(purifier.as_module(), classifier)
# logits = defended_model(images)
#
# The classifier weights are unchanged. Only the input is quantized through
# the clean GSC codebook before inference.
