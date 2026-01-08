import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import os

# ==========================================
# 1. Configuration & Device Setup
# ==========================================
# Hyperparameters suited for CIFAR-10 training on a ResNet-20
BATCH_SIZE = 128
LR = 0.1
EPOCHS = 15  # Reduced for demonstration (Paper uses ~160+)
MOMENTUM = 0.9
WEIGHT_DECAY = 1e-4

device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {device}")

# ==========================================
# 2. The Residual Block (The Core Innovation)
# ==========================================
class BasicBlock(nn.Module):
    """
    The standard building block for ResNets (specifically ResNet-18/34 or CIFAR variants).
    Paper Reference: Section 3.3 and Figure 2.
    """
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock, self).__init__()
        
        # First convolution: F(x) part 1
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        
        # Second convolution: F(x) part 2
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        # The Shortcut Connection
        # If the input and output dimensions differ (due to stride or channel increase),
        # we need to project the input x to match F(x) dimensions.
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes)
            )

    def forward(self, x):
        # 1. Calculate F(x)
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        
        # 2. Add Identity: F(x) + x
        # This is the "Residual Connection"
        out += self.shortcut(x)
        
        # 3. Final Activation
        out = F.relu(out)
        return out

# ==========================================
# 3. ResNet Architecture (CIFAR-10 Variant)
# ==========================================
class ResNetCIFAR(nn.Module):
    """
    Implementation of ResNet specifically designed for CIFAR-10 as per Section 4.2 of the paper.
    Structure: 
    1. Initial Conv (3x3)
    2. Stack 1 (16 filters)
    3. Stack 2 (32 filters)
    4. Stack 3 (64 filters)
    5. Global Average Pooling -> FC
    """
    def __init__(self, block, num_blocks, num_classes=10):
        super(ResNetCIFAR, self).__init__()
        self.in_planes = 16

        # Initial convolution (3x3, unlike 7x7 used in ImageNet)
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)

        # ResNet-20 has n=3, so 3 blocks per layer stack. 
        # Layers: 6n + 2 = 6(3) + 2 = 20.
        self.layer1 = self._make_layer(block, 16, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 32, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 64, num_blocks[2], stride=2)
        
        self.linear = nn.Linear(64 * block.expansion, num_classes)
        
        # Weight initialization (Kaiming He initialization)
        self.apply(self._init_weights)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = F.avg_pool2d(out, 8)
        out = out.view(out.size(0), -1)
        out = self.linear(out)
        return out

def ResNet20():
    # n=3 for CIFAR-10 leads to 6*3 + 2 = 20 layers
    return ResNetCIFAR(BasicBlock, [3, 3, 3])

# ==========================================
# 4. Data Loading (CIFAR-10)
# ==========================================
def get_data_loaders():
    print("Preparing Data...")
    # Standard Data Augmentation for CIFAR as per paper
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        # Normalize with CIFAR-10 mean and std
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    # Download dataset
    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
    trainloader = DataLoader(trainset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)

    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
    testloader = DataLoader(testset, batch_size=100, shuffle=False, num_workers=2)
    
    return trainloader, testloader

# ==========================================
# 5. Training Loop
# ==========================================
def train():
    model = ResNet20().to(device)
    
    # Paper uses SGD with Momentum and Weight Decay
    optimizer = optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)
    
    # Learning rate decay: paper divides by 10 at 32k and 48k iterations (approx epoch 80, 120)
    # Simplified here to StepLR
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
    
    criterion = nn.CrossEntropyLoss()
    
    trainloader, testloader = get_data_loaders()
    
    print(f"Starting training for {EPOCHS} epochs on ResNet-20...")
    
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for i, (inputs, labels) in enumerate(trainloader):
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
        # Validation
        model.eval()
        test_correct = 0
        test_total = 0
        with torch.no_grad():
            for inputs, labels in testloader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, predicted = outputs.max(1)
                test_total += labels.size(0)
                test_correct += predicted.eq(labels).sum().item()
        
        acc = 100. * correct / total
        test_acc = 100. * test_correct / test_total
        print(f"Epoch [{epoch+1}/{EPOCHS}] Loss: {running_loss/len(trainloader):.4f} | Train Acc: {acc:.2f}% | Test Acc: {test_acc:.2f}%")
        
        scheduler.step()

    print("Training Complete.")

if __name__ == "__main__":
    # Ensure data directory exists
    os.makedirs('./data', exist_ok=True)
    train()