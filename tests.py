import unittest
import torch
import torch.nn as nn
from torch.autograd import Variable

# Import the classes from the source code (assuming the source is available or pasted above)
# For the purpose of this test suite, we assume the code provided is in the global namespace
# or imported as module.

class TestResNetCIFAR(unittest.TestCase):
    def setUp(self):
        # Define devices
        self.device = torch.device('cpu')
        
    def test_basic_block_identity(self):
        """Test BasicBlock with stride 1 (Identity Shortcut)"""
        in_planes = 16
        planes = 16
        block = BasicBlock(in_planes, planes, stride=1).to(self.device)
        
        x = torch.randn(2, 16, 32, 32).to(self.device)
        out = block(x)
        
        # Output shape should match input
        self.assertEqual(out.shape, (2, 16, 32, 32))
        
    def test_basic_block_projection(self):
        """Test BasicBlock with stride 2 and channel expansion (Projection Shortcut)"""
        in_planes = 16
        planes = 32
        block = BasicBlock(in_planes, planes, stride=2).to(self.device)
        
        x = torch.randn(2, 16, 32, 32).to(self.device)
        out = block(x)
        
        # Output spatial dims should be halved, channels increased
        self.assertEqual(out.shape, (2, 32, 16, 16))

    def test_resnet20_structure(self):
        """Verify the layer composition of ResNet-20"""
        model = ResNet20()
        
        # Check if layers exist
        self.assertTrue(hasattr(model, 'layer1'))
        self.assertTrue(hasattr(model, 'layer2'))
        self.assertTrue(hasattr(model, 'layer3'))
        
        # ResNet-20 should have 3 blocks per layer stack
        self.assertEqual(len(model.layer1), 3)
        self.assertEqual(len(model.layer2), 3)
        self.assertEqual(len(model.layer3), 3)

    def test_forward_pass_cifar_shape(self):
        """Test forward pass with standard CIFAR-10 input shape (3, 32, 32)"""
        model = ResNet20().to(self.device)
        model.eval()
        
        # Batch of 4 images
        input_tensor = torch.randn(4, 3, 32, 32).to(self.device)
        output = model(input_tensor)
        
        # Expect output (Batch_Size, Num_Classes)
        self.assertEqual(output.shape, (4, 10))

    def test_backward_pass(self):
        """Ensure gradients flow through the network"""
        model = ResNet20().to(self.device)
        model.train()
        
        input_tensor = torch.randn(2, 3, 32, 32).to(self.device)
        labels = torch.tensor([0, 1]).to(self.device)
        
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        
        optimizer.zero_grad()
        outputs = model(input_tensor)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        # Check if gradients are populated in the first conv layer
        self.assertIsNotNone(model.conv1.weight.grad)
        # Check if gradients are not zero (highly unlikely to be exactly zero)
        self.assertTrue(torch.abs(model.conv1.weight.grad).sum() > 0)

if __name__ == '__main__':
    unittest.main()