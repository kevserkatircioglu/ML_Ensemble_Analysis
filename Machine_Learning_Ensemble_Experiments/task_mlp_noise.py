"""
this code is used to observe the decrease in MLP performance
 by adding noise to the training and test data at different 
 P% ratios (0, 25, 50, 75) and to eliminate simple noise.
   (denoising - PCA) strategy is appliedthis code is used 
   to observe the decrease in MLP perform).

"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score

RND = 42

def add_noise(X, percent, random_state=RND):
    X_noisy = X.copy()
    n_features = X.shape[1]
    k = max(1, int(round(percent/100.0 * n_features)))
    rng = np.random.default_rng(random_state)
    for i in range(X_noisy.shape[0]):
        idx = rng.choice(n_features, size=k, replace=False)
        X_noisy[i, idx] = np.abs(X_noisy[i, idx] - 16.0)
    return X_noisy

def denoise_pca(X_noisy, n_components=20):
    pca = PCA(n_components=n_components, random_state=RND)
    X_proj = pca.fit_transform(X_noisy)
    X_rec = pca.inverse_transform(X_proj)
    return X_rec

def experiment_noise():
    data = load_digits()
    X_train, X_test, y_train, y_test = train_test_split(data.data, data.target, train_size=0.7, random_state=RND)

    Ps = [0, 25, 50, 75]
    for P in Ps:
        Xtr_noisy = add_noise(X_train, P, random_state=RND)
        Xte_noisy = add_noise(X_test, P, random_state=RND+1)
        clf = MLPClassifier(hidden_layer_sizes=(50,), max_iter=200, random_state=RND)
        clf.fit(Xtr_noisy, y_train)
        ypred_train = clf.predict(Xtr_noisy)
        train_acc = accuracy_score(y_train, ypred_train)
        ypred = clf.predict(Xte_noisy)
        acc = accuracy_score(y_test, ypred)
        print(f"P={P}% noise -> Train accuracy: {train_acc:.4f}, Test accuracy: {acc:.4f}")

        Xte_denoised = denoise_pca(Xte_noisy, n_components=30)
        ypred_den = clf.predict(Xte_denoised)
        acc_den = accuracy_score(y_test, ypred_den)
        print(f"  After PCA denoise -> accuracy: {acc_den:.4f}")

    idx = 0
    orig = X_test[idx].reshape(8,8)
    noisy = add_noise(X_test[[idx]], 75, random_state=RND+2).reshape(8,8)
    plt.figure(figsize=(6,3))
    plt.subplot(1,2,1)
    plt.imshow(orig, cmap='gray'); plt.title('Original'); plt.axis('off')
    plt.subplot(1,2,2)
    plt.imshow(noisy, cmap='gray'); plt.title('Noisy (75%)'); plt.axis('off')
    plt.savefig('Noising.pdf')
    plt.show()

if __name__ == "__main__":
    experiment_noise()
