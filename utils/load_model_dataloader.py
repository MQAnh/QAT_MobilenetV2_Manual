import torch
from torchvision import models
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

def Load_model(dirModel = None):
    pretrained_model = models.mobilenet_v2(pretrained=True)
    pretrained_model.classifier[1] = torch.nn.Linear(in_features=1280, out_features=10, bias=True)
    if dirModel is not None : 
        state_dict = torch.load(dirModel, map_location=torch.device('cpu'))
        pretrained_model.load_state_dict(state_dict)
    return pretrained_model

def Load_dataLoader():
    train_transforms = transforms.Compose([
        transforms.RandomCrop(32, padding = 4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.4914, 0.4822, 0.4465), std=(0.2023, 0.1994, 0.2010)),
    ])

    test_transforms = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.4914, 0.4822, 0.4465), std=(0.2023, 0.1994, 0.2010)),
    ])

    train_data = datasets.CIFAR10(
        root = './data',
        train = True,
        download = True,
        transform = train_transforms,
    )

    test_data = datasets.CIFAR10(
        root = './data',
        train = False,
        download = True,
        transform = test_transforms,
    )


    trainLoader = DataLoader(train_data, batch_size = 256, shuffle = True)
    testLoader = DataLoader(test_data, batch_size = 128, shuffle = False)

    return trainLoader, testLoader

def get_model_and_data_loader(dirModel):
    model = Load_model(dirModel)
    data_loader = Load_dataLoader()
    return model, data_loader

# dirModel = 'models/pretrained_model.pth'
# model, data_loader = get_model_and_data_loader(dirModel)
# print(model)
# print(data_loader)
