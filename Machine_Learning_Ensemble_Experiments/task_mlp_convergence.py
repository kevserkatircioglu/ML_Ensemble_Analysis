"""
this code is used to draw a graph showing how the loss (error) 
values of the Multilayer Perceptron (MLP) model converge 
according to the number of iterations during training.(Figure 4).

"""
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

def plot_mlp_convergence():
    data = load_digits()
    X_train, X_test, y_train, y_test = train_test_split(data.data, data.target, train_size=0.7, random_state=42)
    clf = MLPClassifier(hidden_layer_sizes=(50,), max_iter=100, random_state=42)
    clf.fit(X_train, y_train)
    losses = clf.loss_curve_
    plt.figure()
    plt.plot(range(1, len(losses)+1), losses, marker='o')
    plt.xlabel('Iteration'); plt.ylabel('Loss'); plt.title('MLP loss curve (1 hidden layer, 50 neurons)')
    plt.grid(True)
    plt.savefig('MLP_Convergence.pdf')
    plt.show()

if __name__ == "__main__":
    plot_mlp_convergence()
