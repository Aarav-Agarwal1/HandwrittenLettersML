#import necessary libraries
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset, DataLoader

# get data
data = pd.read_csv("A_Z Handwritten Data.csv")

#in that dataset the first column is the label (A is 0, B is 1, etc)
#and the columns after that are the pixel values
#so we are splitting the label and the pixels in this step
labels = data.iloc[:, 0].values #get first character
pixels = data.iloc[:, 1:].values #get every character except first character

# the dataset had pixels from 0 to 255, so scale everything down by dividing for stable training
pixels = pixels / 255.0

#split data into test (20%) and train (80%)
X_train, X_test, y_train, y_test = train_test_split(
    pixels, labels, test_size=0.2, random_state=42
)

#basically pytorch (the thing we are using to train the model)
#operates on things called tensors, so you convert the data
#into the necessary format before training it

#float32: pixels
X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

#long: class labels
y_train = torch.tensor(y_train, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)


train_dataset = TensorDataset(X_train, y_train) # pairs image (pixels) to label
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
#batch size changes how many images the model is trained on at once
#if ur curious change the batchsize and see what differences there are

#same thing but for test data instead of train data
test_dataset = TensorDataset(X_test, y_test)
test_loader = DataLoader(test_dataset, batch_size=64)

# Building MLP model
model = nn.Sequential(
    nn.Linear(784, 256),
    nn.ReLU(),
    nn.Linear(256, 128),
    nn.ReLU(),
    nn.Linear(128, 26)
)

loss_fn = nn.CrossEntropyLoss() #measure how wrong model is
optimizer = torch.optim.Adam(model.parameters(), lr=0.001) #optimizing model weights

#how many times it is trained, you can play around with the number an
#see what difference it makes
epochs = 10

for epoch in range(epochs):
    total_loss = 0

    for batch_X, batch_y in train_loader: #train_loader: training data
        outputs = model(batch_X) #feed images
        loss = loss_fn(outputs, batch_y) #calculate error

        optimizer.zero_grad()
        loss.backward()
        optimizer.step() #adjusts the model to make it better next time

        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss/len(train_loader)}")
    #prints result for the epoch, you should see the numbers decrease
    #every time as the model slowly gets better

# Evaluate accuracy
correct = 0
total = 0

#next part just tests the model one last time on the resting data
with torch.no_grad():
    for batch_X, batch_y in test_loader: #test_loader: testing data
        outputs = model(batch_X)
        predictions = torch.argmax(outputs, dim=1)

        correct += (predictions == batch_y).sum().item()
        total += batch_y.size(0)

accuracy = correct / total
print("Test Accuracy:", accuracy)
#should be pretty high ideally, final evaluation of model