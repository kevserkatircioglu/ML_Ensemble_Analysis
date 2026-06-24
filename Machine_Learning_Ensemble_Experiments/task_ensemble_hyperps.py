"""
This code combines the predictions of 10 MLP base classifiers 
with different hyperparameter settings (different hidden layer 
architectures, h=1 to 10) using VotingClassifier 
(soft voting).his code combines the predictions of 
10 MLP base classifiers with .

"""
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import accuracy_score

RND = 42

def build_and_evaluate(num_models=10):
    data = load_breast_cancer()
    X_train, X_test, y_train, y_test = train_test_split(data.data, data.target, train_size=0.7, random_state=RND)
    models = []
    for h in range(1, num_models+1):
        layer_sizes = tuple(2**i for i in range(h, 0, -1))
        clf = MLPClassifier(hidden_layer_sizes=layer_sizes, max_iter=500, random_state=RND+h)
        clf.fit(X_train, y_train)
        acc_train = accuracy_score(y_train, clf.predict(X_train))
        acc_test = accuracy_score(y_test, clf.predict(X_test))
        print(f"model h={h}, layers={layer_sizes}, train_acc={acc_train:.4f}, test_acc={acc_test:.4f}")
        models.append((f'mlp{h}', clf))

    ensemble = VotingClassifier(estimators=models, voting='soft')
    ensemble.fit(X_train, y_train)
    ens_acc = accuracy_score(y_test, ensemble.predict(X_test))
    print(f"Ensemble test accuracy: {ens_acc:.4f}")

if __name__ == "__main__":
    build_and_evaluate(num_models=10)
