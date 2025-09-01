import torch
from torch import nn, optim

def evaluate_model(model, testLoader, device, criterion) :
  running_loss = 0
  running_accuracy = 0
  numSample = 0

  model.eval()
  model.to(device)

  for inputs, labels in testLoader :
    inputs = inputs.to(device)
    labels = labels.to(device)

    outputs = model(inputs)
    _, predicts = torch.max(outputs, 1)
    loss = criterion(outputs, labels)

    running_loss += loss.item() * len(labels)
    running_accuracy += (labels == predicts).sum()
    numSample += len(labels)

  eval_loss = running_loss / numSample
  eval_accuracy = running_accuracy / numSample * 100
  return eval_loss, eval_accuracy

def train_model(model, trainLoader, testLoader, device, learning_rate = 1e-1, num_epochs = 50, criterion = None, optimizer = None, scheduler = None) :
  if criterion is None : 
    criterion = nn.CrossEntropyLoss()
  if (optimizer is None):
    optimizer = optim.SGD(model.parameters(), lr = learning_rate, momentum = 0.9, weight_decay = 1e-4)
  if (scheduler is None):
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones = [40], gamma = 1e-1, last_epoch = -1)

  model.to(device)
  model.eval()
  eval_loss, eval_accuracy = evaluate_model(model, testLoader, device, criterion)

  print(f"\t evaluate loss : {eval_loss}, evaluate accuracy : {eval_accuracy}")

  for epoch in range(num_epochs) :

    model.train()

    running_loss = 0
    running_correct = 0

    for inputs, labels in trainLoader :

      inputs = inputs.to(device)
      labels = labels.to(device)

      optimizer.zero_grad()

      outputs = model(inputs)
      _, predicts = torch.max(outputs, 1)
      loss = criterion(outputs, labels)

      loss.backward()
      optimizer.step()

      running_loss += loss.item() * len(inputs)
      running_correct += torch.sum(predicts == labels)

    train_loss = running_loss / len(trainLoader.dataset)
    train_accuracy = running_correct / len(trainLoader.dataset) * 100

    model.eval()
    eval_loss, eval_accuracy = evaluate_model(model, testLoader, device, criterion)

    scheduler.step()

    print(f"Epoch : {epoch+1}")
    print(f"\t train loss : {train_loss}, train accuracy : {train_accuracy}")
    print(f"\t evaluate loss : {eval_loss}, evaluate accuracy : {eval_accuracy}")

  return model


