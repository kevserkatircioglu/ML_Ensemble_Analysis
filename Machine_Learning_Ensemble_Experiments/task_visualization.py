"""
This code visualizes the test data points of the 
Single-Layer Perceptron (Perceptron) model trained on 
3-feature (3D) synthetic data and the hypothesis plane
 it learns on a 3-dimensional graph.

"""
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  
from sklearn.datasets import make_classification
from sklearn.linear_model import Perceptron
from sklearn.model_selection import train_test_split

def create_3d_dataset(n_samples=1000, random_state=42):
    X, y = make_classification(n_samples=n_samples, n_features=3, n_informative=3,
                               n_redundant=0, n_classes=2, random_state=random_state)
    return X, y

def plot_decision_plane(ax, clf, xlim, ylim, alpha=0.5, color='yellow'):
    w = clf.coef_.ravel()
    b = clf.intercept_[0]
    xx, yy = np.meshgrid(np.linspace(*xlim, 10), np.linspace(*ylim, 10))
    if abs(w[2]) < 1e-6:
        return
    zz = (-w[0]*xx - w[1]*yy - b) / w[2]
    ax.plot_surface(xx, yy, zz, color=color, alpha=alpha)

def visualize_3d():
    X, y = create_3d_dataset(n_samples=800)
    X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.7, random_state=42)
    clf = Perceptron(max_iter=1000, tol=1e-3, random_state=42)
    clf.fit(X_train, y_train)

    fig = plt.figure(figsize=(8,6))
    ax = fig.add_subplot(111, projection='3d')
    colors = ['red' if label==0 else 'blue' for label in y_test]
    ax.scatter(X_test[:,0], X_test[:,1], X_test[:,2], c=colors, s=20, alpha=0.7)
    xlim = (X_test[:,0].min(), X_test[:,0].max())
    ylim = (X_test[:,1].min(), X_test[:,1].max())
    plot_decision_plane(ax, clf, xlim, ylim)
    ax.set_xlabel('x1'); ax.set_ylabel('x2'); ax.set_zlabel('x3')
    plt.title('Perceptron decision plane + test samples')
    plt.savefig('3D_Decision_Boundary.pdf')
    plt.show()

if __name__ == "__main__":
    visualize_3d()
