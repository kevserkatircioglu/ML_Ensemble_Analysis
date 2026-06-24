"""
This code analyzes the training and testing performance (Accuracy) 
of the MLP model as the number of Hidden layers increases 
(from h=1 to H). Architecture: [2^h, 2^(h-TThis code analyzes the
 training and testing performance (Accuracy) of the MLP model 
 as re 6).

"""
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

def hidden_layer_experiment(H=10):
    data = load_digits()
    X_train, X_test, y_train, y_test = train_test_split(data.data, data.target, train_size=0.7, random_state=42)
    train_scores = []
    test_scores = []
    sizes = []
    for h in range(1, H+1):
        layer_sizes = tuple(2**i for i in range(h, 0, -1)) 
        clf = MLPClassifier(hidden_layer_sizes=layer_sizes, max_iter=300, random_state=42)
        clf.fit(X_train, y_train)
        train_scores.append(accuracy_score(y_train, clf.predict(X_train)))
        test_scores.append(accuracy_score(y_test, clf.predict(X_test)))
        sizes.append(sum(layer_sizes))  
        print(f"h={h}, layers={layer_sizes}, train_acc={train_scores[-1]:.4f}, test_acc={test_scores[-1]:.4f}")

    plt.figure()
    x = list(range(1, H+1))
    plt.plot(x, train_scores, marker='o', label='Train Accuracy')
    plt.plot(x, test_scores, marker='s', label='Test Accuracy')
    plt.xlabel('Number of hidden layers (h)')
    plt.ylabel('Accuracy')
    plt.title('Accuracy vs Hidden Layer Count')
    plt.legend()
    plt.grid(True)
    plt.savefig('Hidden_Layer_Analysis.pdf')
    plt.show()

if __name__ == "__main__":
    hidden_layer_experiment(H=10)
