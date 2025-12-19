import torch
import torch.nn as nn
import torch.onnx

# 1. Define Dummy Model
class VoxPathModel(nn.Module):
    def __init__(self):
        super(VoxPathModel, self).__init__()
        # Input: [Batch, 2] -> Pitch, Amplitude
        self.fc1 = nn.Linear(2, 4)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(4, 2)
        # Output: [Batch, 2] -> Logits for [Healthy, Pathology]
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        out = self.fc1(x)
        out = self.relu(out)
        out = self.fc2(out)
        return self.softmax(out)

# 2. Instantiate and Weight Initialization (Deterministic for demo)
model = VoxPathModel()
with torch.no_grad():
    model.fc1.weight.fill_(0.5)
    model.fc1.bias.fill_(0.0)
    model.fc2.weight.fill_(0.5)
    model.fc2.bias.fill_(0.0)

model.eval()

# 3. Create dummy input
# Shape: [1, 2]
dummy_input = torch.randn(1, 2, requires_grad=True)

# 4. Export to ONNX
output_path = "voxpath_model.onnx"
torch.onnx.export(
    model,
    dummy_input,
    output_path,
    export_params=True,
    opset_version=11,
    do_constant_folding=True,
    input_names=['input'],
    output_names=['output'],
    dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
)

print(f"Model exported to {output_path}")

# 5. Quick Verification
try:
    import onnx
    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)
    print("ONNX Check: Passed")
except ImportError:
    print("onnx library not installed, skipping verification")
