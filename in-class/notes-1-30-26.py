import matplotlib.pyplot as plt
import numpy as np
import torch

# def plot(m, b=2):
#     x = np.linspace(0,10,100)
#     y = m*x+b
#     print(x)
#     print(y)
#     plt.plot(x, y)

#     plt.show()
#     return

# plot(3)

x = torch.linspace(0,10,100) #evenly spaced out 100 numbers from 0 to 10
y = 2*x+1 + torch.randn(100)*2 #points from a line with noise

print(y.dtype)
plt.plot(x,y, label="Data points", color="blue", alpha=0.6)
plt.show()

X = torch.stack([x, torch.ones(100,)], dim=1)
test_X = torch.stack([x, torch.ones(100,)], dim=0)
print(X[0:10,:])
print(test_X[:10])
Y = y.view(100, 1)
alpha = torch.linalg.lstsq(X,Y).solution
print(alpha)
a,b = alpha[0,0].item(), alpha[1,0].item()
print(a,b)

plt.plot(x, a*x+b, label="Fitted Line", color = "red")
plt.plot(x,y, label="Data points", color="blue", alpha=0.6)
plt.show()
