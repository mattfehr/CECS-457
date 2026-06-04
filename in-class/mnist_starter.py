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
train_dataset = datasets.MNIST(root='./data', train=True, download=False, transform=transform)
train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True)
print("after train dataset", flush=True)

# Download and load the test data
test_dataset = datasets.MNIST(root='./data', train=False, download=False, transform=transform)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=64, shuffle=False) #data loader is an object that grabs a batch of data
#data loader class is an iterable
print("after test dataset", flush=True)

print("data loaded")

# Example: get a batch of training data
images, labels = next(iter(train_loader))   #grabs the next batch of data
print("Batch of images shape:", images.shape)   #64x1x28x28 --> batch by color channel (grayscale so 1) by height by width
print("Batch of labels shape:", labels.shape)   #64x1 --> batch size is 64 so 64 images and 64 labels

# print(labels.dtype) #torch.int64 
# print(labels[13]) #tensor(#)
# plt.imshow(images[13].squeeze(), cmap="gray")   #squeeze removes dimensions that have length 1
# plt.show()

class SimpleNN(nn.Module):
    def __init__(self):
        super(SimpleNN, self).__init__()
        self.l1 = nn.Linear(28*28, 128) # input layer to hidden layer --> the layer is 28x28 (for flattened image) with 128 outputs for the layer
        self.relu = nn.ReLU()   # Activation function
        self.l2 = nn.Linear(128,10) # hidden layer to output layer --> use the 128 outputs as the new input and get 10 outputs
        #self.final = F.softmax()

    def forward(self, x):
        x = x.reshape(-1, 784)  # -1 automaticallt figures out how to get it to 784 (64 for -1 would also work)
        o1 = self.l1(x) #expects batch by flat vector
        o1 = self.relu(o1)
        o2 = self.l2(o1)        #returns logits
        #o2 = self.final(o2)
        return o2

myNetwork = SimpleNN()
print(myNetwork)

# # Define the device
# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# print(f'Using device: {device}')
# # Move model to GPU
# myNetwork.to(device)

# Attempt : Call layer 1 on a batch of data and print the output shape
flatten_images = torch.flatten(images, start_dim=1) #note pytorch doesnt care about the batch dimension
print(myNetwork.l1(flatten_images).shape)

print(myNetwork.forward(images))
print(myNetwork(images).shape) #calls forward by itself

#view weights
params = list(myNetwork.parameters())
print(params)
print(params[0].shape)  #matrix for first layer of weights
print(params[1].shape)  #bias for second layer of weights
print(params[2].shape)  
print(params[3].shape)

num_params = sum(p.numel() for p in myNetwork.parameters()) #numel --> number of elements in tensor
print(num_params)

# training

# todo: 
# Dfine a loss function
loss = torch.nn.CrossEntropyLoss()
# loss = torch.nn.NLLLoss() this allows softmax in architecture
print(type(loss))
# Perform optimization step
# optim = torch.optim.SGD(myNetwork.parameters(), lr=0.01) #do gradient descent on a batch hoping that optimization works for the next batches too
# rather than doing gd on the whole example set
optim = torch.optim.Adam(myNetwork.parameters(), lr=0.001) #give some importance to history (what direction has worked best in the past momentum) + gradient 

# Todo: write a for lopp that gets a new batch of data, evaluates the output of the model on that data
# calculates the loss, takes the gradient, takes optimizer step, repea, print loss

loss_history = []
for i in range(1000):
    images, labels = next(iter(train_loader))   #grabs the next batch of data

    # Evaluate the (untrained) model using the loss function
    outputs = myNetwork(images)
    loss_value = loss(outputs, labels)
    #print(loss_value)
    optim.zero_grad() #resets gradients to 0 preventing previous batches from affecting current update

    # take the gradient
    loss_value.backward() #take derivitive of loss with regards to weights and back propogates it

    # perform optimization step
    optim.step()

    # Todo: re evaluate loss on the same batch of data nad verify its smaller
    outputs = myNetwork(images)
    loss_value = loss(outputs, labels)
    #print(loss_value)
    loss_history.append(loss_value.item())

plt.plot(loss_history)
plt.title("Model Loss")
plt.ylabel('Loss')
plt.xlabel("Step")
plt.show()

# try to test
test_images, test_labels = next(iter(test_loader))
print(test_images.shape)
predictions = myNetwork(test_images)
img = test_images[0,:]
plt.imshow(img.reshape(28,28), cmap="gray")
plt.show()
prediction_logits = myNetwork(img)
print(prediction_logits)
prediction_probs = F.softmax(prediction_logits, dim=1)
print(prediction_probs)
print(prediction_logits.argmax()) #returns index

#grab a batch of test data
#make model prediction 
#correctly convert predictions to probabilities
#find the model predicted class
#count the number of correct classification
#calculate the rate of correct classificaition
test_images, test_labels = next(iter(test_loader))
correct = 0
with torch.no_grad():
    for i in range(test_images.size(0)):
        img = test_images[i]
        label = test_labels[i]
        prediction_logits = myNetwork(img)
        prediction_probs = F.softmax(prediction_logits, dim=1)
        conf, pred = torch.max(prediction_probs, dim=1) #returns confidence and index
        if pred.item() == label:
            correct += 1
print(f"Iterating Accuracy: {(correct/test_images.size(0))*100}%")

#without iterating
with torch.no_grad():
    logits = myNetwork(test_images)
    confs, preds = torch.max(logits, dim=1)
    correct_tensor = (preds == test_labels)
    correct = correct_tensor.sum().item()
print(f"Vectorization Accuracy: {(correct/test_images.size(0))*100}%")

# get above 90% accuracy for the entire test set
total_correct = 0
total_samples = 0
with torch.no_grad():
    for images, labels in test_loader:
        logits = myNetwork(images)
        confs, predictions = torch.max(logits, dim=1)
        correct_tensor = (preds == test_labels)
        total_correct += correct_tensor.sum().item()
        total_samples += labels.size(0)
print(f"Total Accuracy Full Test Set: {(total_correct/total_samples)*100}%")


