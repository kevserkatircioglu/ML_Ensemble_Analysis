"""
This code combines the predictions of three basic classifiers of 
different types (e.g. SVC, DT, LR) with VotingClassifier
 (soft voting).his code combines the predictions of three basic 
 classifiers of different types (e.g. SVC, DT, LR) with Votin.
 
"""
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import cross_val_score
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import VotingClassifier
import numpy as np

def ensemble_eval():
    data = load_breast_cancer()
    X, y = data.data, data.target
    clf1 = SVC(probability=True, random_state=42)
    clf2 = DecisionTreeClassifier(random_state=42)
    clf3 = LogisticRegression(max_iter=1000, random_state=42)

    for clf, name in [(clf1, 'SVC'), (clf2, 'DecisionTree'), (clf3, 'LogisticRegression')]:
        scores = cross_val_score(clf, X, y, cv=5)
        print(f"{name} CV acc: {scores.mean():.4f} (+/- {scores.std():.4f})")

    ensemble = VotingClassifier(estimators=[('svc', clf1), ('dt', clf2), ('lr', clf3)], voting='soft')
    ens_scores = cross_val_score(ensemble, X, y, cv=5)
    print(f"Voting ensemble CV acc: {ens_scores.mean():.4f} (+/- {ens_scores.std():.4f})")

if __name__ == "__main__":
    ensemble_eval()
