from utils.load_model_dataloader import get_model_and_data_loader
from torch.utils.data import dataloader
import matplotlib.pyplot as plt

dirModel = None
model, data = get_model_and_data_loader(dirModel)

trainDataLoader, testDataLoader = data

def poisonImage(image):
    for k in range(len(image)):
        for i in range(0, 4) : 
            for j in range(0, 4) :
                image[k][i][j] = 0
    return image

def dataPoisoning(trainLoader, percent = 0.2, targetClass = 1) :
    """
    use for create poison data
    -------------------
    input : 
        trainLoader
        percent
    -------------------
    output : 
        targetLoader, trainLoader
    """

    szTargetData = int(len(trainLoader) * percent)
    targetData = [] 

    plt.figure(figsize=(10,10))
    for id, data in enumerate(trainLoader):
        if (id == szTargetData) :
            break
        inputs, labels = data
        for i in range(len(inputs)):
            labels[i] = targetClass
            inputs[i] = poisonImage(inputs[i])
            plt.imshow(inputs[i].permute(1, 2, 0))

            exit(0)
            targetData.append((inputs[i], labels[i]))

    print(len(targetData))

    targetLoader = dataloader(targetData, batch_size = 1)
    return targetLoader, trainLoader
    
        

targetData, trainDataLoader = dataPoisoning(trainDataLoader, percent=0.2)