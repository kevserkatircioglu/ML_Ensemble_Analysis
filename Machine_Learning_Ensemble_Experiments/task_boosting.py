"""
This code uses the Logistic Regression (SGDClassifier, log_loss)
    base learners to implement AdaBoost (n_estimators=4). 
    Test data for eachde uses the Logistic Regression
   (SGDClassifier, log_loss) base learners subgraph. (Figure 8)

"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.linear_model import SGDClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.base import clone

def plot_decision_boundary(ax, clf, X, y, title):
    x_min, x_max = X[:,0].min()-0.5, X[:,0].max()+0.5
    y_min, y_max = X[:,1].min()-0.5, X[:,1].max()+0.5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200), np.linspace(y_min, y_max, 200))
    
    Z = clf.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    ax.contourf(xx, yy, Z, alpha=0.3)
    ax.scatter(X[:,0], X[:,1], c=y, s=20, edgecolor='k')
    ax.set_title(title)

def boosting_visual():
    X, y = make_moons(n_samples=300, noise=0.2, random_state=42)
    
    base = SGDClassifier(loss='log_loss', max_iter=1000, tol=1e-3, random_state=42)
    adb = AdaBoostClassifier(estimator=clone(base), n_estimators=4, random_state=42)
    adb.fit(X, y)

    fig, axes = plt.subplots(1, 4, figsize=(16,4))
    
    if not hasattr(adb, 'estimators_'):
        print("Hata: Model estimator listesini oluşturamadı.")
        return

    for i, est in enumerate(adb.estimators_):
        ax = axes[i]
        plot_decision_boundary(ax, est, X, y, title=f'Learner #{i+1}')
    
    plt.tight_layout()
    plt.savefig('BaseLearner Visualization.pdf')
    plt.show()

if __name__ == "__main__":
    boosting_visual()