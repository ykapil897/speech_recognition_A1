import torch
from privacy_module import PrivacyVoiceModel

model = PrivacyVoiceModel()

# Fake input (simulate mel)
mel = torch.randn(2, 80, 150)

# Example styles
style = torch.tensor([0, 2])

out = model(mel, style)

print("Input:", mel.shape)
print("Output:", out.shape)