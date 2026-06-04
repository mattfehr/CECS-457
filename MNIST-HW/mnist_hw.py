import torch
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
import torch.nn as nn #all the deep learning stuff needed is in nn
import torch.nn.functional as F #if you need one time use functions that you wont edit - so dont need the class/object versions

# Define a transform to normalize the data
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.,), (1.,))  #shift the means to 0 and the standard deviations to 1
])

# Download and load the training data
train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True)
print("after train dataset", flush=True)

# Download and load the test data
test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=1000, shuffle=False) #data loader is an object that grabs a batch of data
#data loader class is an iterable
print("after test dataset", flush=True)

# 1 Choose the model output, either as softmax probabilities or logits. 
# 2 Based on your choice, use the corresponding loss function (we discussed this in class)
class SimpleNN(nn.Module):
    def __init__(self):
        super(SimpleNN, self).__init__()
        self.l1 = nn.Linear(28*28, 128) # input layer to hidden layer --> the layer is 28x28 (for flattened image) with 128 outputs for the layer
        self.relu = nn.ReLU()   # Activation function
        self.l2 = nn.Linear(128,10) # hidden layer to output layer --> use the 128 outputs as the new input and get 10 outputs

    def forward(self, x):
        x = x.reshape(-1, 784)  # -1 automaticallt figures out how to get it to 784 (64 for -1 would also work)
        o1 = self.l1(x) #expects batch by flat vector
        o1 = self.relu(o1)
        o2 = self.l2(o1)        #returns logits as final output
        return o2

myNetwork = SimpleNN()
loss = torch.nn.CrossEntropyLoss() #CE for logits

# 3 Train your model using Adam optimizer, monitor the loss values during training
optimizer = torch.optim.Adam(myNetwork.parameters(), lr=0.001)
loss_history = []

# 4 Train the model multiple epochs. 
for epoch in range(5):  #point of epochs is to get different combinations of data points in batches
    for images, labels in train_loader:
        outputs = myNetwork(images)
        loss_value = loss(outputs, labels)
        optimizer.zero_grad() #resets gradients to 0 preventing previous batches from affecting current update
        loss_value.backward() #take derivitive of loss with regards to weights and back propogates it
        optimizer.step() #perform optimization step
        loss_history.append(loss_value.item())

# 5 Using your  test data, evaluate the model accuracy (use all of the test data to find average accuracy)
# 6 Report the final accuracy rate, then
myNetwork.eval()
total_correct = 0
total_samples = 0
with torch.no_grad():
    for images, labels in test_loader:
        logits = myNetwork(images)
        predictions = logits.argmax(dim=1)  
        correct_tensor = (predictions == labels)
        total_correct += correct_tensor.sum().item()
        total_samples += labels.size(0)
print(f"Total Accuracy Full Test Set: {((total_correct/total_samples)*100):.2f}%")

# 7 Find an example where the model misclassifies the input, plot the input image, report the model's class prediction and the true class, report the model's predicted probabilities. 
mislabeled_image = None
actual_label = None
incorrect_prediction = None
mislabeled_probs = None
with torch.no_grad():
    for images, labels in test_loader:
        logits = myNetwork(images)
        confs, predictions = torch.max(logits, dim=1)
        incorrect_tensor = (predictions != labels)
    
        if incorrect_tensor.any():
            idx = incorrect_tensor.nonzero(as_tuple=True)[0][0].item()  # first wrong in this batch
            mislabeled_image = images[idx]
            actual_label = labels[idx].item()
            incorrect_prediction = predictions[idx].item()
            mislabel_probs = F.softmax(logits[idx], dim=0)
            break

plt.imshow(mislabeled_image.reshape(28,28), cmap="gray")
plt.show()

print(f"Model's class prediction: {incorrect_prediction}")
print(f"The true class: {actual_label}")
print(f"Predicted Probabilities: {mislabel_probs}")

# Loss history plot
plt.plot(loss_history)
plt.title("Model Loss")
plt.ylabel('Loss')
plt.xlabel("Step")
plt.show()