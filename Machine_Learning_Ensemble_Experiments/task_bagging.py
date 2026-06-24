"""
This code is used to manually Bagging (or Pasting)
 the eight basic MLP classifiers using the implementation.
   The correct classification numbers of each basic learner
     and the ensemble model formed by majority voting on the test 
     datade is used to manually BagginT format.

"""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from collections import Counter

RND = 42

def train_ensemble(X_train, y_train, X_test, y_test, n_learners=8, method='pasting'):
    n = X_train.shape[0]
    learners = []
    indices_list = []
    if method == 'pasting':
        idxs = np.array_split(np.arange(n), n_learners)
        indices_list = idxs
    else:  # bagging
        rng = np.random.default_rng(RND)
        indices_list = [rng.integers(0, n, size=n) for _ in range(n_learners)]

    for i, idx in enumerate(indices_list):
        clf = MLPClassifier(hidden_layer_sizes=(16,8,4,2), max_iter=1000, random_state=RND+i)
        clf.fit(X_train[idx], y_train[idx])
        learners.append(clf)

    preds = []
    for i, clf in enumerate(learners, start=1):
        y_pred = clf.predict(X_test)
        correct = int((y_pred == y_test).sum())
        total = y_test.shape[0]
        print(f"learner #{i}: {correct}/{total}")
        preds.append(y_pred)

    preds = np.asarray(preds)  
    majority = []
    for col in preds.T:
        votes = Counter(col)
        majority.append(votes.most_common(1)[0][0])
    majority = np.array(majority)
    bagging_correct = int((majority == y_test).sum())
    print(f"bagging: {bagging_correct}/{y_test.shape[0]} (majority vote)")

def main(method='pasting'):
    data = load_digits()
    X_train, X_test, y_train, y_test = train_test_split(data.data, data.target, train_size=0.7, random_state=RND)
    train_ensemble(X_train, y_train, X_test, y_test, n_learners=8, method=method)

if __name__ == "__main__":
    main(method='bagging')
