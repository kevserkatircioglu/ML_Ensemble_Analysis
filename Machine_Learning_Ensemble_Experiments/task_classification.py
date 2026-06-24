"""
This code was tested with different data sizes (n), 
number of samples (m) and number of iterations (100/500),
 Single Layer Perceptron (sklearn.This code was tested with 
 different data sizes (n), number of samples (m) and number 
 of iterations (100/500), Single Layer Perceptron 
 (sklearn.list to Table 1)

"""
import time
import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import Perceptron
from sklearn.model_selection import train_test_split

RND = 42

def run_single_experiment(n_features, n_samples, max_iter, repeats=10, random_state=RND):
    times = []
    errors = []
    for r in range(repeats):
        X, y = make_classification(n_samples=n_samples, n_features=n_features,
                                   n_informative=max(1, int(n_features/2)), n_redundant=0,
                                   n_classes=2, random_state=random_state + r)
        X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.7, random_state=random_state)
        clf = Perceptron(max_iter=max_iter, tol=None, random_state=random_state)
        t0 = time.perf_counter()
        clf.fit(X_train, y_train)
        t1 = time.perf_counter()
        ms = (t1 - t0) * 1000.0
        y_pred = clf.predict(X_test)
        err = int((y_pred != y_test).sum())  
        times.append(ms)
        errors.append(err)
    return np.mean(times), np.mean(errors)

def table1_analysis():
    combos = [
        (100, 10_000),
        (1000, 10_000),
        (100, 100_000),
        (100, 250_000),
    ]
    for max_iter in (100, 500):
        print(f"=== max_iter = {max_iter} ===")
        for n, m in combos:
            t_avg, err_avg = run_single_experiment(n_features=n, n_samples=m, max_iter=max_iter, repeats=10)
            print(f"n={n}, m={m}, iter={max_iter} -> Training Time (ms): {t_avg:.1f}, Error (count): {err_avg:.1f}")

if __name__ == "__main__":
    table1_analysis()
